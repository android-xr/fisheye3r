#include <cstddef>
#include <iostream>
#include <sstream>
#include <cstdlib>   // Added for std::getenv
#include <GL/gl.h>
#include "opengl/egl.h"

namespace opengl {

void assertEGLError(const char* msg) {
    EGLint error = eglGetError();
    std::string m = msg;

    if (error != EGL_SUCCESS) {
        std::stringstream s;
        s << "EGL error at " << m << " with error code: " << error;
        s << " (0x" << std::hex << error << ")";
        throw std::runtime_error(s.str());
    }
}

EGLDisplay initEGL() {
    static const int MAX_DEVICES = 12;
    EGLDeviceEXT eglDevs[MAX_DEVICES];
    EGLint numDevices;
    EGLDisplay eglDpy;

    PFNEGLQUERYDEVICESEXTPROC eglQueryDevicesEXT =
    (PFNEGLQUERYDEVICESEXTPROC)
    eglGetProcAddress("eglQueryDevicesEXT");

    PFNEGLGETPLATFORMDISPLAYEXTPROC eglGetPlatformDisplayEXT =
    (PFNEGLGETPLATFORMDISPLAYEXTPROC)
    eglGetProcAddress("eglGetPlatformDisplayEXT");

    if (!eglQueryDevicesEXT || !eglGetPlatformDisplayEXT) {
        throw std::runtime_error("EGL extensions not supported");
    }

    eglQueryDevicesEXT(MAX_DEVICES, eglDevs, &numDevices);
    std::cout << "Detected " << numDevices << " devices" << std::endl;

    // --- NEW: Select GPU based on CUDA_VISIBLE_DEVICES ---
    // In your bash script, you set CUDA_VISIBLE_DEVICES=$i
    const char* env_gpu_id = std::getenv("CUDA_VISIBLE_DEVICES");
    int target_gpu_index = (env_gpu_id) ? std::atoi(env_gpu_id) : 0;

    // Safety check: if target index is out of bounds, default back to 0
    if (target_gpu_index >= numDevices) {
        std::cerr << "Warning: CUDA_VISIBLE_DEVICES=" << target_gpu_index
                  << " exceeds detected devices. Defaulting to 0." << std::endl;
        target_gpu_index = 0;
    }
    // -----------------------------------------------------

    EGLint major, minor;
    bool found = false;

    // We specifically target the index provided by the environment
    for (EGLint i = 0; i < numDevices; i++) {
        // Skip all devices except the one we want
        if (i != target_gpu_index) continue;

        eglDpy = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT,
                                    eglDevs[i], NULL);

        if (eglGetError() == EGL_SUCCESS && eglDpy != EGL_NO_DISPLAY) {
            if (eglInitialize(eglDpy, &major, &minor) == EGL_TRUE) {
                std::cout << "Successfully initialized EGL on Device " << i << std::endl;
                std::cout << "Using EGL version " << major << "." << minor << std::endl;
                found = true;
                break;
            }
        }
    }

    if (!found) {
        throw std::runtime_error("Failed to initialize EGL on the requested device index.");
    }

    // 2. Select an appropriate configuration
    EGLint numConfigs;
    EGLConfig eglCfg;
    eglChooseConfig(eglDpy, configAttribs, &eglCfg, 1, &numConfigs);
    assertEGLError("eglChooseConfig");

    // 3. Create a surface
    EGLSurface eglSurf = eglCreatePbufferSurface(eglDpy, eglCfg, pbufferAttribs);
    assertEGLError("eglCreatePbufferSurface");

    // 4. Bind the API
    eglBindAPI(EGL_OPENGL_API);
    assertEGLError("eglBindAPI");

    // 5. Create a context and make it current
    EGLContext eglCtx = eglCreateContext(eglDpy, eglCfg, EGL_NO_CONTEXT, NULL);
    assertEGLError("eglCreateContext");

    eglMakeCurrent(eglDpy, eglSurf, eglSurf, eglCtx);
    assertEGLError("eglMakeCurrent");

    // Print final hardware confirmation
    std::cout << "OpenGL Renderer: " << glGetString(GL_RENDERER) << std::endl;
    std::cout << "OpenGL Version:  " << glGetString(GL_VERSION) << std::endl;

    return eglDpy;
}

void terminateEGL(EGLDisplay eglDpy) {
    eglTerminate(eglDpy);
}

} // namespace opengl
