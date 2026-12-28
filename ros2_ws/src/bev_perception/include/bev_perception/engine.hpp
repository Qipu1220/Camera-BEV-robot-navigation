#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bev_perception
{
/// Runs one BEV model on the GPU. Model contract:
///   input  "images"     uint8   [cameras, height, width, 3], RGB
///   output "occupancy"  float32 [1, 1, cells, cells], probability
/// Normalisation belongs in the model, so raw images are uploaded once.
class Engine
{
public:
  /// Builds the TensorRT engine for the GPU of this machine. Throws on failure.
  Engine(const std::string & onnx_path, bool fp16);
  ~Engine();
  Engine(const Engine &) = delete;
  Engine & operator=(const Engine &) = delete;

  std::size_t cameras() const;
  std::size_t height() const;
  std::size_t width() const;
  std::size_t cells() const;

  /// Pinned input buffer for one camera (height * width * 3 bytes).
  std::uint8_t * input(std::size_t camera);
  /// Runs the model on the input buffers and waits for the result.
  const std::vector<float> & infer();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace bev_perception
