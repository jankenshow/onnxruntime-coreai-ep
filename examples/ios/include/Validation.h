#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Blocking: invoke off the main thread. Returned JSON is owned by the caller.
char* coreai_ios_validate(const char* fixtures, const char* plugin, int32_t cpu_only);
void coreai_ios_free_report(char* report);
#ifdef __cplusplus
}
#endif
