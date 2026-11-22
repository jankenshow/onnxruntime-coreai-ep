import Foundation
import CoreAI
import CCoreAIBridge

private struct BridgeError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

// The caller owns output memory until completion; each request gets its own buffers.
private struct HostTensor: @unchecked Sendable {
    let name: String
    let shape: [Int]
    let pointer: UnsafeMutableRawPointer
    let count: Int

    init(_ value: CoreAITensor) throws {
        guard let name = value.name, let pointer = value.data,
              value.rank <= 16, value.rank == 0 || value.shape != nil else {
            throw BridgeError("invalid tensor descriptor")
        }
        self.name = String(cString: name)
        guard !self.name.isEmpty else { throw BridgeError("empty tensor name") }
        shape = value.rank == 0 ? [] : Array(UnsafeBufferPointer(start: value.shape, count: Int(value.rank))).map {
            Int($0)
        }
        var elements = 1
        for dimension in shape {
            let product = elements.multipliedReportingOverflow(by: dimension)
            guard dimension > 0, !product.overflow else { throw BridgeError("invalid or overflowing shape") }
            elements = product.partialValue
        }
        let bytes = elements.multipliedReportingOverflow(by: MemoryLayout<Float>.stride)
        guard !bytes.overflow, bytes.partialValue == value.byte_count,
              Int(bitPattern: pointer) % MemoryLayout<Float>.alignment == 0 else {
            throw BridgeError("FP32 buffer size or alignment mismatch")
        }
        self.pointer = pointer
        count = elements
    }
}

private final class Completion: @unchecked Sendable {
    let callback: CoreAICompletion
    let context: UnsafeMutableRawPointer?
    init(_ callback: @escaping CoreAICompletion, _ context: UnsafeMutableRawPointer?) {
        self.callback = callback
        self.context = context
    }
    func finish(_ model: UnsafeMutableRawPointer? = nil, error: (any Error)? = nil) {
        if let error {
            String(describing: error).withCString { callback(context, 1, nil, $0) }
        } else {
            callback(context, 0, model, nil)
        }
    }
}

private final class ModelHandle: Sendable {
    let model: AIModel
    let function: InferenceFunction
    init(_ model: AIModel, _ function: InferenceFunction) {
        self.model = model
        self.function = function
    }
}

private func validate(_ tensors: [HostTensor], names: [String],
                      descriptor: (String) -> InferenceValue.Descriptor?) throws {
    guard tensors.count == names.count, Set(tensors.map(\.name)) == Set(names) else {
        throw BridgeError("tensor names/count do not match function signature")
    }
    for tensor in tensors {
        guard case .ndArray(let expected) = descriptor(tensor.name),
              expected.scalarType == .float32, expected.shape == tensor.shape else {
            throw BridgeError("tensor '\(tensor.name)' shape/type differs from Core AI signature")
        }
    }
}

@c(coreai_bridge_available)
public func available() -> Int32 {
    #if arch(arm64)
    #if os(macOS) || os(iOS)
    if #available(macOS 27, iOS 27, *) { return 1 }
    #endif
    #endif
    return 0
}

@c(coreai_bridge_load)
public func load(_ path: UnsafePointer<CChar>?, _ function: UnsafePointer<CChar>?, _ cpuOnly: Int32,
                 _ callback: CoreAICompletion?, _ context: UnsafeMutableRawPointer?) {
    guard let callback else { return }
    let completion = Completion(callback, context)
    guard let path, let function else {
        completion.finish(error: BridgeError("null model path or function")); return
    }
    let url = URL(fileURLWithPath: String(cString: path))
    let name = String(cString: function)
    guard FileManager.default.fileExists(atPath: url.path), !name.isEmpty else {
        completion.finish(error: BridgeError("model path does not exist or function name is empty")); return
    }
    Task.detached {
        do {
            let model = try await AIModel(contentsOf: url, options: cpuOnly == 1 ? .cpuOnly : .default)
            guard let function = try model.loadFunction(named: name) else {
                throw BridgeError("Core AI function '\(name)' not found")
            }
            completion.finish(Unmanaged.passRetained(ModelHandle(model, function)).toOpaque())
        } catch { completion.finish(error: error) }
    }
}

@c(coreai_bridge_run)
public func run(_ model: UnsafeMutableRawPointer?, _ inputs: UnsafePointer<CoreAITensor>?, _ inputCount: Int,
                _ outputs: UnsafePointer<CoreAITensor>?, _ outputCount: Int,
                _ callback: CoreAICompletion?, _ context: UnsafeMutableRawPointer?) {
    guard let callback else { return }
    let completion = Completion(callback, context)
    do {
        guard let model, inputCount >= 0, outputCount >= 0,
              inputCount == 0 || inputs != nil, outputCount == 0 || outputs != nil else {
            throw BridgeError("null model or tensor array")
        }
        let handle = Unmanaged<ModelHandle>.fromOpaque(model).takeUnretainedValue()
        let incoming = try UnsafeBufferPointer(start: inputs, count: inputCount).map(HostTensor.init)
        let outgoing = try UnsafeBufferPointer(start: outputs, count: outputCount).map(HostTensor.init)
        let signature = handle.function.descriptor
        try validate(incoming, names: signature.inputNames, descriptor: signature.inputDescriptor)
        try validate(outgoing, names: signature.outputNames, descriptor: signature.outputDescriptor)
        // Copy inputs before returning, while their caller-provided storage is valid.
        var copied: [String: NDArray] = [:]
        for tensor in incoming {
            let scalars = Array(UnsafeBufferPointer(start: tensor.pointer.assumingMemoryBound(to: Float.self),
                                                   count: tensor.count))
            copied[tensor.name] = NDArray(scalars: scalars, shape: tensor.shape)
        }
        let ready = copied
        Task.detached {
            do {
                var result = try await handle.function.run(inputs: ready)
                for tensor in outgoing {
                    guard let value = result.remove(tensor.name), let array = value.ndArray,
                          array.scalarType == .float32, array.shape == tensor.shape else {
                        throw BridgeError("invalid Core AI output '\(tensor.name)'")
                    }
                    array.view(as: Float.self).withUnsafePointer { source, _, strides in
                        let destination = tensor.pointer.assumingMemoryBound(to: Float.self)
                        for index in 0..<tensor.count {
                            var remainder = index
                            var offset = 0
                            for dimension in tensor.shape.indices.reversed() {
                                offset += (remainder % tensor.shape[dimension]) * strides[dimension]
                                remainder /= tensor.shape[dimension]
                            }
                            destination[index] = source[offset]
                        }
                    }
                }
                completion.finish()
            } catch { completion.finish(error: error) }
        }
    } catch { completion.finish(error: error) }
}

@c(coreai_bridge_release)
public func release(_ model: UnsafeMutableRawPointer?) {
    if let model { Unmanaged<ModelHandle>.fromOpaque(model).release() }
}
