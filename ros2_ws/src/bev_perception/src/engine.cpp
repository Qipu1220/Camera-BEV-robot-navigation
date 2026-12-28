#include "bev_perception/engine.hpp"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <iostream>
#include <stdexcept>

namespace bev_perception
{
namespace
{
class Logger : public nvinfer1::ILogger
{
  void log(Severity severity, const char * message) noexcept override
  {
    if (severity <= Severity::kWARNING) {std::cerr << "[TensorRT] " << message << std::endl;}
  }
};

void check(cudaError_t error)
{
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error));
  }
}

void require(bool ok, const char * what)
{
  if (!ok) {throw std::runtime_error(std::string("TensorRT: ") + what);}
}
}  // namespace

struct Engine::Impl
{
  Logger logger;  // must outlive every TensorRT object below
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  void * host_input = nullptr;
  void * device_input = nullptr;
  void * device_output = nullptr;
  std::size_t cameras = 0, height = 0, width = 0, cells = 0;
  std::vector<float> output;

  ~Impl()
  {
    context.reset();
    if (stream) {cudaStreamDestroy(stream);}
    if (host_input) {cudaFreeHost(host_input);}
    if (device_input) {cudaFree(device_input);}
    if (device_output) {cudaFree(device_output);}
  }

  std::size_t input_bytes() const {return cameras * height * width * 3;}
};

Engine::Engine(const std::string & onnx_path, bool fp16)
: impl_(std::make_unique<Impl>())
{
  auto & m = *impl_;
  {
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(m.logger));
    require(builder != nullptr, "cannot create builder");
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0));
    std::unique_ptr<nvonnxparser::IParser> parser(
      nvonnxparser::createParser(*network, m.logger));
    require(
      parser && parser->parseFromFile(
        onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)),
      ("cannot parse " + onnx_path).c_str());
    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (fp16) {config->setFlag(nvinfer1::BuilderFlag::kFP16);}
    std::unique_ptr<nvinfer1::IHostMemory> plan(
      builder->buildSerializedNetwork(*network, *config));
    require(plan != nullptr, "engine build failed");
    m.runtime.reset(nvinfer1::createInferRuntime(m.logger));
    require(m.runtime != nullptr, "cannot create runtime");
    m.engine.reset(m.runtime->deserializeCudaEngine(plan->data(), plan->size()));
  }
  require(m.engine != nullptr, "cannot load engine");
  require(m.engine->getNbIOTensors() == 2, "model must have one input and one output");

  const auto in = m.engine->getTensorShape("images");
  require(
    in.nbDims == 4 && in.d[0] > 0 && in.d[1] > 0 && in.d[2] > 0 && in.d[3] == 3 &&
    m.engine->getTensorDataType("images") == nvinfer1::DataType::kUINT8,
    "input 'images' must be uint8 [cameras, height, width, 3]");
  const auto out = m.engine->getTensorShape("occupancy");
  require(
    out.nbDims == 4 && out.d[0] == 1 && out.d[1] == 1 && out.d[2] > 0 && out.d[2] == out.d[3] &&
    m.engine->getTensorDataType("occupancy") == nvinfer1::DataType::kFLOAT,
    "output 'occupancy' must be float32 [1, 1, cells, cells]");
  m.cameras = in.d[0];
  m.height = in.d[1];
  m.width = in.d[2];
  m.cells = out.d[2];
  m.output.resize(m.cells * m.cells);

  check(cudaStreamCreate(&m.stream));
  check(cudaHostAlloc(&m.host_input, m.input_bytes(), cudaHostAllocDefault));
  check(cudaMalloc(&m.device_input, m.input_bytes()));
  check(cudaMalloc(&m.device_output, m.output.size() * sizeof(float)));
  m.context.reset(m.engine->createExecutionContext());
  require(m.context != nullptr, "cannot create execution context");
  require(
    m.context->setTensorAddress("images", m.device_input) &&
    m.context->setTensorAddress("occupancy", m.device_output), "cannot bind buffers");
}

Engine::~Engine() = default;

std::size_t Engine::cameras() const {return impl_->cameras;}
std::size_t Engine::height() const {return impl_->height;}
std::size_t Engine::width() const {return impl_->width;}
std::size_t Engine::cells() const {return impl_->cells;}

std::uint8_t * Engine::input(std::size_t camera)
{
  return static_cast<std::uint8_t *>(impl_->host_input) +
         camera * impl_->height * impl_->width * 3;
}

const std::vector<float> & Engine::infer()
{
  auto & m = *impl_;
  check(cudaMemcpyAsync(
      m.device_input, m.host_input, m.input_bytes(), cudaMemcpyHostToDevice, m.stream));
  require(m.context->enqueueV3(m.stream), "inference failed");
  check(cudaMemcpyAsync(
      m.output.data(), m.device_output, m.output.size() * sizeof(float),
      cudaMemcpyDeviceToHost, m.stream));
  check(cudaStreamSynchronize(m.stream));
  return m.output;
}
}  // namespace bev_perception
