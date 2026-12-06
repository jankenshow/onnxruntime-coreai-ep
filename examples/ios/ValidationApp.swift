import UIKit
import Darwin
import CCoreAIValidation

@main
@MainActor
final class AppDelegate: UIResponder, UIApplicationDelegate {
    func application(_ application: UIApplication, configurationForConnecting session: UISceneSession,
                     options: UIScene.ConnectionOptions) -> UISceneConfiguration {
        let configuration = UISceneConfiguration(name: "Validation", sessionRole: session.role)
        configuration.delegateClass = SceneDelegate.self
        return configuration
    }
}

@MainActor
final class SceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?
    func scene(_ scene: UIScene, willConnectTo session: UISceneSession, options: UIScene.ConnectionOptions) {
        guard let scene = scene as? UIWindowScene else { return }
        let window = UIWindow(windowScene: scene)
        window.rootViewController = UINavigationController(rootViewController: ValidationViewController())
        window.makeKeyAndVisible()
        self.window = window
    }
}

@MainActor
private final class ValidationViewController: UIViewController {
    private let runButton = UIButton(type: .system)
    private let shareButton = UIButton(type: .system)
    private let cpuOnly = UISwitch()
    private let result = UITextView()
    private var reportURL: URL?
    private var automatedRunID: String?
    private var didAutoRun = false

    override func viewDidLoad() {
        super.viewDidLoad()
        title = "Core AI validation"
        view.backgroundColor = .systemBackground
        cpuOnly.isOn = true
        let label = UILabel()
        label.text = "Core AI CPU only"
        let policy = UIStackView(arrangedSubviews: [label, cpuOnly])
        policy.axis = .horizontal
        runButton.setTitle("Run validation", for: .normal)
        runButton.addTarget(self, action: #selector(run), for: .touchUpInside)
        shareButton.setTitle("Share report", for: .normal)
        shareButton.addTarget(self, action: #selector(share), for: .touchUpInside)
        shareButton.isEnabled = false
        result.isEditable = false
        result.font = .monospacedSystemFont(ofSize: 12, weight: .regular)
        result.text = "Run validates native assets first, then the ORT plugin when included."
        let stack = UIStackView(arrangedSubviews: [policy, runButton, shareButton, result])
        stack.axis = .vertical
        stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: view.safeAreaLayoutGuide.topAnchor, constant: 16),
            stack.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor, constant: -16),
            stack.leadingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.leadingAnchor, constant: 16),
            stack.trailingAnchor.constraint(equalTo: view.safeAreaLayoutGuide.trailingAnchor, constant: -16),
        ])
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        let environment = ProcessInfo.processInfo.environment
        guard !didAutoRun, let runID = environment["COREAI_VALIDATION_RUN_ID"] else { return }
        didAutoRun = true
        let policy = environment["COREAI_VALIDATION_POLICY"] ?? "cpu_only"
        guard runID.range(of: "^[A-Za-z0-9_-]{1,100}$", options: .regularExpression) != nil,
              policy == "cpu_only" || policy == "default" else {
            print("Invalid Core AI validation automation request")
            exit(1)
        }
        automatedRunID = runID
        cpuOnly.isOn = policy == "cpu_only"
        run()
    }

    @objc private func share() {
        guard let reportURL else { return }
        let controller = UIActivityViewController(activityItems: [reportURL], applicationActivities: nil)
        controller.popoverPresentationController?.sourceView = shareButton
        present(controller, animated: true)
    }

    @objc private func run() {
        guard let resources = Bundle.main.resourceURL else { result.text = "Missing app resources"; return }
        let fixtures = resources.appendingPathComponent("fixtures").path
        let plugin = Bundle.main.bundleURL.appendingPathComponent("Frameworks/CoreAIExecutionProvider.framework/CoreAIExecutionProvider").path
        let policy: Int32 = cpuOnly.isOn ? 1 : 0
        let destination: URL
        do {
            let directory = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                       appropriateFor: nil, create: true)
            if let automatedRunID {
                let runDirectory = directory.appendingPathComponent("Validation/\(automatedRunID)", isDirectory: true)
                try FileManager.default.createDirectory(at: runDirectory, withIntermediateDirectories: true)
                destination = runDirectory.appendingPathComponent("report.json")
            } else {
                destination = directory.appendingPathComponent("coreai-validation-\(UUID().uuidString).json")
            }
            var initial: [String: Any] = ["completed": false, "policy": cpuOnly.isOn ? "cpu_only" : "default",
                                          "progress": ["phase": "app_start"], "cases": []]
            if let automatedRunID { initial["run_id"] = automatedRunID }
            try JSONSerialization.data(withJSONObject: initial).write(to: destination, options: .atomic)
            guard setenv("COREAI_VALIDATION_PROGRESS_PATH", destination.path, 1) == 0 else {
                throw NSError(domain: "CoreAIValidation", code: 2)
            }
        } catch { result.text = "Cannot initialize validation progress: \(error)"; return }
        runButton.isEnabled = false
        cpuOnly.isEnabled = false
        shareButton.isEnabled = false
        reportURL = nil
        result.text = "Running; model specialization may take time."
        Task {
            let text = await Task.detached(priority: .userInitiated) {
                fixtures.withCString { fixtures in
                    plugin.withCString { plugin in
                        guard let report = coreai_ios_validate(fixtures, plugin, policy) else {
                            return "{\"completed\":false,\"error\":\"Could not allocate report\"}"
                        }
                        defer { coreai_ios_free_report(report) }
                        return String(cString: report)
                    }
                }
            }.value
            var passed = false
            do {
                guard var report = try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] else {
                    throw NSError(domain: "CoreAIValidation", code: 1)
                }
                report["platform"] = "iOS"
                report["os_version"] = UIDevice.current.systemVersion
                report["timestamp"] = ISO8601DateFormatter().string(from: Date())
                if let automatedRunID { report["run_id"] = automatedRunID }
                let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
                let url = destination
                try data.write(to: url, options: .atomic)
                result.text = String(decoding: data, as: UTF8.self)
                reportURL = url
                shareButton.isEnabled = true
                passed = report["completed"] as? Bool == true && report["coreai_direct"] as? String == "passed"
                    && report["ort_ep"] as? String == "passed"
                    && (report["ort_cpu_reference"] == nil || report["ort_cpu_reference"] as? String == "passed")
                print("Core AI validation report: \(url.lastPathComponent); passed=\(passed)")
            } catch { result.text = text + "\nReport save error: \(error)" }
            runButton.isEnabled = true
            cpuOnly.isEnabled = true
            if automatedRunID != nil {
                fflush(stdout)
                fflush(stderr)
                exit(passed ? 0 : 1)
            }
        }
    }
}
