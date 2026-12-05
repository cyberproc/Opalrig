#include "ocl/device.h"

#include <algorithm>
#include <map>
#include <set>
#include <sstream>

#include "core/log.h"

namespace opal {
const std::map<std::string, std::string>& embedded_kernels();

namespace ocl {

void check(cl_int err, const char* what) {
  if (err != CL_SUCCESS) throw Error(what, err);
}

static std::string dev_str(cl_device_id d, cl_device_info p) {
  size_t n = 0;
  clGetDeviceInfo(d, p, 0, nullptr, &n);
  std::string s(n, '\0');
  clGetDeviceInfo(d, p, n, &s[0], nullptr);
  while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) s.pop_back();
  return s;
}
template <typename T> static T dev_val(cl_device_id d, cl_device_info p) {
  T v{};
  clGetDeviceInfo(d, p, sizeof(T), &v, nullptr);
  return v;
}

bool DeviceInfo::is_nvidia() const {
  return vendor.find("NVIDIA") != std::string::npos || platform_name.find("NVIDIA") != std::string::npos;
}
bool DeviceInfo::is_amd() const {
  return vendor.find("Advanced Micro Devices") != std::string::npos || vendor.find("AMD") != std::string::npos;
}

// PCI bus number via cl_khr_pci_bus_info, NVIDIA or AMD vendor queries.
static int query_pci_bus(cl_device_id id, const std::string& ext) {
  if (ext.find("cl_khr_pci_bus_info") != std::string::npos) {
    cl_uint info[4] = {};  // domain, bus, device, function
    if (clGetDeviceInfo(id, 0x410F /* CL_DEVICE_PCI_BUS_INFO_KHR */, sizeof info, info, nullptr) == CL_SUCCESS)
      return (int)info[1];
  }
  if (ext.find("cl_nv_device_attribute_query") != std::string::npos) {
    cl_uint bus = 0;
    if (clGetDeviceInfo(id, 0x4008 /* CL_DEVICE_PCI_BUS_ID_NV */, sizeof bus, &bus, nullptr) == CL_SUCCESS) return (int)bus;
  }
  if (ext.find("cl_amd_device_attribute_query") != std::string::npos) {
    unsigned char topo[24] = {};  // cl_device_topology_amd: type(4) unused(17) bus device function
    if (clGetDeviceInfo(id, 0x4037 /* CL_DEVICE_TOPOLOGY_AMD */, sizeof topo, topo, nullptr) == CL_SUCCESS &&
        topo[0] == 1 /* CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD */)
      return topo[21];
  }
  return -1;
}

std::vector<DeviceInfo> list_devices() {
  cl_uint np = 0;
  cl_int err = clGetPlatformIDs(0, nullptr, &np);
  if (err == -1001 /* CL_PLATFORM_NOT_FOUND_KHR */ || np == 0) return {};
  check(err, "clGetPlatformIDs");
  std::vector<cl_platform_id> plats(np);
  check(clGetPlatformIDs(np, plats.data(), nullptr), "clGetPlatformIDs");
  std::vector<DeviceInfo> out;
  for (cl_uint pi = 0; pi < np; pi++) {
    size_t n = 0;
    clGetPlatformInfo(plats[pi], CL_PLATFORM_NAME, 0, nullptr, &n);
    std::string pname(n, '\0');
    clGetPlatformInfo(plats[pi], CL_PLATFORM_NAME, n, &pname[0], nullptr);
    while (!pname.empty() && pname.back() == '\0') pname.pop_back();
    cl_uint nd = 0;
    if (clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
    std::vector<cl_device_id> ids(nd);
    clGetDeviceIDs(plats[pi], CL_DEVICE_TYPE_ALL, nd, ids.data(), nullptr);
    for (cl_device_id id : ids) {
      DeviceInfo d;
      d.index = (int)out.size();
      d.platform_index = (int)pi;
      d.platform = plats[pi];
      d.platform_name = pname;
      d.id = id;
      d.name = dev_str(id, CL_DEVICE_NAME);
      d.vendor = dev_str(id, CL_DEVICE_VENDOR);
      d.driver_version = dev_str(id, CL_DRIVER_VERSION);
      d.version = dev_str(id, CL_DEVICE_VERSION);
      d.extensions = dev_str(id, CL_DEVICE_EXTENSIONS);
      d.type = dev_val<cl_device_type>(id, CL_DEVICE_TYPE);
      d.global_mem = dev_val<cl_ulong>(id, CL_DEVICE_GLOBAL_MEM_SIZE);
      d.max_alloc = dev_val<cl_ulong>(id, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
      d.local_mem = dev_val<cl_ulong>(id, CL_DEVICE_LOCAL_MEM_SIZE);
      d.compute_units = dev_val<cl_uint>(id, CL_DEVICE_MAX_COMPUTE_UNITS);
      d.max_wg_size = dev_val<size_t>(id, CL_DEVICE_MAX_WORK_GROUP_SIZE);
      d.pci_bus = query_pci_bus(id, d.extensions);
      out.push_back(d);
    }
  }
  return out;
}

Kernel Program::kernel(const char* name) const {
  cl_int err;
  cl_kernel k = clCreateKernel(p_, name, &err);
  check(err, (std::string("clCreateKernel ") + name).c_str());
  return Kernel(k);
}

std::string kernel_source(const std::string& file) {
  auto& m = embedded_kernels();
  auto it = m.find(file);
  if (it == m.end()) throw std::runtime_error("embedded kernel not found: " + file);
  return it->second;
}

// Inline `#include "file"` directives (each file at most once).
static std::string preprocess(const std::string& file, std::set<std::string>& seen) {
  if (!seen.insert(file).second) return "";
  std::istringstream in(kernel_source(file));
  std::string line, out;
  while (std::getline(in, line)) {
    size_t p = line.find("#include \"");
    if (p != std::string::npos && line.find_first_not_of(" \t") == p) {
      size_t q = line.find('"', p + 10);
      out += preprocess(line.substr(p + 10, q - p - 10), seen);
      continue;
    }
    out += line;
    out += '\n';
  }
  return out;
}

static void CL_CALLBACK ctx_notify(const char* errinfo, const void*, size_t, void*) {
  LOGD("opencl", errinfo);
}

Context::Context(const DeviceInfo& dev) : dev_(dev) {
  cl_int err;
  cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)dev.platform, 0};
  ctx_ = clCreateContext(props, 1, &dev.id, ctx_notify, nullptr, &err);
  check(err, "clCreateContext");
#if defined(CL_VERSION_2_0) && CL_TARGET_OPENCL_VERSION >= 200
  q_ = clCreateCommandQueueWithProperties(ctx_, dev.id, nullptr, &err);
#else
  q_ = clCreateCommandQueue(ctx_, dev.id, 0, &err);
#endif
  check(err, "clCreateCommandQueue");
}

Context::~Context() {
  if (q_) { clFinish(q_); clReleaseCommandQueue(q_); }
  if (ctx_) clReleaseContext(ctx_);
}

Program Context::build(const std::string& file, const std::string& options) const {
  std::set<std::string> seen;
  std::string src = preprocess(file, seen);
  const char* s = src.c_str();
  size_t len = src.size();
  cl_int err;
  cl_program p = clCreateProgramWithSource(ctx_, 1, &s, &len, &err);
  check(err, "clCreateProgramWithSource");
  std::string opts = options;
  err = clBuildProgram(p, 1, &dev_.id, opts.c_str(), nullptr, nullptr);
  size_t n = 0;
  clGetProgramBuildInfo(p, dev_.id, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
  std::string blog(n, '\0');
  clGetProgramBuildInfo(p, dev_.id, CL_PROGRAM_BUILD_LOG, n, &blog[0], nullptr);
  if (err != CL_SUCCESS) {
    clReleaseProgram(p);
    LOGE("opencl", "build of ", file, " failed:\n", blog);
    throw Error("clBuildProgram(" + file + ")", err);
  }
  return Program(p);
}

Buffer Context::alloc(size_t bytes, cl_mem_flags flags) const {
  cl_int err;
  cl_mem m = clCreateBuffer(ctx_, flags, bytes ? bytes : 1, nullptr, &err);
  check(err, ("clCreateBuffer(" + std::to_string(bytes) + " bytes)").c_str());
  return Buffer(m, bytes);
}
void Context::write(const Buffer& b, const void* src, size_t bytes, size_t off) const {
  if (bytes) check(clEnqueueWriteBuffer(q_, b.get(), CL_TRUE, off, bytes, src, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
}
void Context::read(const Buffer& b, void* dst, size_t bytes, size_t off) const {
  if (bytes) check(clEnqueueReadBuffer(q_, b.get(), CL_TRUE, off, bytes, dst, 0, nullptr, nullptr), "clEnqueueReadBuffer");
}
void Context::fill_zero(const Buffer& b, size_t bytes) const {
  std::vector<uint8_t> z(bytes, 0);
  write(b, z.data(), bytes);
}
void Context::run(const Kernel& k, size_t global, size_t local, size_t offset) const {
  size_t off = offset;
  check(clEnqueueNDRangeKernel(q_, k.get(), 1, offset ? &off : nullptr, &global, local ? &local : nullptr, 0, nullptr, nullptr),
        "clEnqueueNDRangeKernel");
}
void Context::run2d(const Kernel& k, const size_t global[2], const size_t local[2]) const {
  check(clEnqueueNDRangeKernel(q_, k.get(), 2, nullptr, global, local, 0, nullptr, nullptr), "clEnqueueNDRangeKernel(2d)");
}
void Context::finish() const { check(clFinish(q_), "clFinish"); }

}  // namespace ocl
}  // namespace opal
