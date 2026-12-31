{
  description = "Binary draft vocabulary retrieval in CUDA Rust for Qwen4 on NVIDIA GB10";
  inputs.kernel-builder.url = "github:huggingface/kernels/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f";
  outputs = { self, kernel-builder }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
    };
}
