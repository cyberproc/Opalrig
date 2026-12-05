#pragma once
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace opal {
namespace ocl {

struct Error : std::runtime_error {
  cl_int code;
  Error(const std::string& what, cl_int c) : std::runtime_error(what + " (OpenCL error " + std::to_string(c) + ")"), code(c) {}
};
void check(cl_int err, const char* what);

struct DeviceInfo {
  int index = -1;  // global index across all platforms (what -d refers to)
  int platform_index = -1;
  cl_platform_id platform = nullptr;
  cl_device_id id = nullptr;
  std::string name, vendor, platform_name, driver_version, version, extensions;
  cl_device_type type = 0;
  uint64_t global_mem = 0, max_alloc = 0, local_mem = 0;
  uint32_t compute_units = 0;
  size_t max_wg_size = 0;
  int pci_bus = -1;  // PCI bus number when the driver reports it (NV/AMD/KHR extensions)
  bool is_gpu() const { return (type & CL_DEVICE_TYPE_GPU) || (type & CL_DEVICE_TYPE_ACCELERATOR); }
  bool is_nvidia() const;
  bool is_amd() const;
  bool has_extension(const std::string& e) const { return extensions.find(e) != std::string::npos; }
};

// All devices of all platforms; GPUs and CPUs alike (callers filter).
std::vector<DeviceInfo> list_devices();

class Buffer {
 public:
  Buffer() = default;
  Buffer(cl_mem m, size_t size) : mem_(m), size_(size) {}
  Buffer(Buffer&& o) noexcept : mem_(o.mem_), size_(o.size_) { o.mem_ = nullptr; }
  Buffer& operator=(Buffer&& o) noexcept {
    if (this != &o) { reset(); mem_ = o.mem_; size_ = o.size_; o.mem_ = nullptr; }
    return *this;
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { reset(); }
  void reset() { if (mem_) clReleaseMemObject(mem_); mem_ = nullptr; size_ = 0; }
  cl_mem get() const { return mem_; }
  size_t size() const { return size_; }
  explicit operator bool() const { return mem_ != nullptr; }

 private:
  cl_mem mem_ = nullptr;
  size_t size_ = 0;
};

class Kernel {
 public:
  Kernel() = default;
  explicit Kernel(cl_kernel k) : k_(k) {}
  Kernel(Kernel&& o) noexcept : k_(o.k_) { o.k_ = nullptr; }
  Kernel& operator=(Kernel&& o) noexcept {
    if (this != &o) { if (k_) clReleaseKernel(k_); k_ = o.k_; o.k_ = nullptr; }
    return *this;
  }
  Kernel(const Kernel&) = delete;
  ~Kernel() { if (k_) clReleaseKernel(k_); }
  cl_kernel get() const { return k_; }

  template <typename T> Kernel& arg(cl_uint i, const T& v) {
    check(clSetKernelArg(k_, i, sizeof(T), &v), "clSetKernelArg");
    return *this;
  }
  Kernel& arg(cl_uint i, const Buffer& b) {
    cl_mem m = b.get();
    check(clSetKernelArg(k_, i, sizeof(cl_mem), &m), "clSetKernelArg(buffer)");
    return *this;
  }
  Kernel& local_arg(cl_uint i, size_t bytes) {
    check(clSetKernelArg(k_, i, bytes, nullptr), "clSetKernelArg(local)");
    return *this;
  }

 private:
  cl_kernel k_ = nullptr;
};

class Program {
 public:
  Program() = default;
  explicit Program(cl_program p) : p_(p) {}
  Program(Program&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
  Program& operator=(Program&& o) noexcept {
    if (this != &o) { if (p_) clReleaseProgram(p_); p_ = o.p_; o.p_ = nullptr; }
    return *this;
  }
  ~Program() { if (p_) clReleaseProgram(p_); }
  Kernel kernel(const char* name) const;
  cl_program get() const { return p_; }

 private:
  cl_program p_ = nullptr;
};

// One OpenCL context + in-order queue on one device.
class Context {
 public:
  explicit Context(const DeviceInfo& dev);
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  const DeviceInfo& device() const { return dev_; }
  // Builds an embedded kernel file. `#include "x.h"` lines are resolved
  // against the embedded kernel set before compilation.
  Program build(const std::string& file, const std::string& options = "") const;

  Buffer alloc(size_t bytes, cl_mem_flags flags = CL_MEM_READ_WRITE) const;
  void write(const Buffer& b, const void* src, size_t bytes, size_t offset = 0) const;
  void read(const Buffer& b, void* dst, size_t bytes, size_t offset = 0) const;
  void fill_zero(const Buffer& b, size_t bytes) const;
  void run(const Kernel& k, size_t global, size_t local = 0, size_t offset = 0) const;
  void run2d(const Kernel& k, const size_t global[2], const size_t local[2]) const;
  void finish() const;

 private:
  DeviceInfo dev_;
  cl_context ctx_ = nullptr;
  cl_command_queue q_ = nullptr;
};

// Embedded kernel sources (generated at build time).
std::string kernel_source(const std::string& file);

}  // namespace ocl
}  // namespace opal
