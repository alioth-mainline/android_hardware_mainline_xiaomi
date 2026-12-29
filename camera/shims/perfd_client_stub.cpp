/*
 * SPDX-FileCopyrightText: The LineageOS Project
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal no-op libqti-perfd-client stub for stock Xiaomi CamX / CHI
 * (com.qti.chi.override.so). Without this library, ExtensionModule skips
 * creating PerfLockManager and later dereferences a NULL PerfLockManager*
 * in ExtensionModule::OverrideProcessRequest() on photo capture.
 */

#include <cstdint>

extern "C" {

int perf_lock_acq(int handle, int /*duration*/, int* /*list*/, int /*num_args*/) {
    return handle > 0 ? handle : 1;
}

int perf_lock_rel(int handle) {
    return handle;
}

int perf_hint(int /*hint*/, const char* /*pkg*/, int /*duration*/, int /*type*/) {
    return 1;
}

int perf_get_feedback(int /*req*/, const char* /*pkg*/) {
    return 0;
}

}  // extern "C"
