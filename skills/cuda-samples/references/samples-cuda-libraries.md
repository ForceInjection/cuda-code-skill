# CUDA Libraries Samples

> v13.4 note: upstream removed `simpleCUBLAS`, `batchCUBLAS`, `simpleCUFFT`,
> `conjugateGradient`, and `histEqualizationNPP`. For pure cuBLAS API patterns
> (`cublasSgemm`, `cublasSgemmBatched`, `cublasLtMatmul`) consult the local
> `cuda-knowledge` cublas docs (`cublas-docs/2-using-the-cublas-api/`).

## 6.1 conjugateGradientCudaGraphs

- **Path**: `cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu`
- **URL**: <https://github.com/NVIDIA/cuda-samples/blob/master/cpp/4_CUDA_Libraries/conjugateGradientCudaGraphs/conjugateGradientCudaGraphs.cu>
- **Pattern**: Complete Conjugate Gradient solver combining cuBLAS (dot, axpy) + cuSPARSE (`cusparseSpMV`), with the whole CG iteration captured into a CUDA Graph via Stream Capture and replayed — the reference pattern for graph-accelerated numerical solvers
- **Arch**: All
- **Lines**: ~460

```cuda
// Capture one full CG iteration (cusparseSpMV + cublasDdot/axpy) into a graph
cudaStreamBeginCapture(stream1, cudaStreamCaptureModeGlobal);
cusparseSpMV(cusparseHandle, CUSPARSE_OPERATION_NON_TRANSPOSE,
             &alpha, matA, vecP, &beta, vecAp, ...);      // Ap = A * p
cublasDdot(cublasHandle, N, d_p, 1, d_Ap, 1, &dot);       // pAp
cudaStreamEndCapture(stream1, &graph);
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
// Replay iterations with zero per-launch CPU overhead
cudaGraphLaunch(graphExec, streamForGraph);
```

## 6.2 conjugateGradientMultiBlockCG

- **Path**: `cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu`
- **URL**: <https://github.com/NVIDIA/cuda-samples/blob/master/cpp/4_CUDA_Libraries/conjugateGradientMultiBlockCG/conjugateGradientMultiBlockCG.cu>
- **Pattern**: Pure-CUDA Conjugate Gradient with a multi-block (grid-level) dot-product reduction using cooperative groups grid sync — no library calls, shows how to hand-roll the BLAS primitives a CG solver needs
- **Arch**: All
- **Lines**: ~529

```cuda
// Grid-wide dot product via cooperative groups (multi-block reduction)
grid_group grid = cg::this_grid();
__shared__ float partial[...];
// per-block partial reduction, then grid.sync() + final combine kernel
```

## 6.3 oceanFFT

- **Path**: `cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp`
- **URL**: <https://github.com/NVIDIA/cuda-samples/blob/master/cpp/4_CUDA_Libraries/oceanFFT/oceanFFT.cpp>
- **Pattern**: Frequency-domain ocean simulation via cuFFT 2D: `cufftPlan2d` → forward `cufftExecC2C` → spectrum multiply (dispersion kernel in `oceanFFT_kernel.cu`) → inverse transform, with OpenGL interop for display
- **Arch**: All
- **Lines**: ~903

```cuda
cufftHandle fftPlan;
cufftPlan2d(&fftPlan, meshSize, meshSize, CUFFT_C2R);
cufftExecC2C(fftPlan, h_fftData, h_fftData, CUFFT_FORWARD);   // height spectrum
generateSpectrumKernel<<<...>>>(...);                          // dispersion multiply
cufftExecC2C(fftPlan, d_fftData, d_fftData, CUFFT_INVERSE);    // back to spatial
cufftDestroy(fftPlan);
```

## 6.4 cubDeviceFind

- **Path**: `cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu`
- **URL**: <https://github.com/NVIDIA/cuda-samples/blob/master/cpp/4_CUDA_Libraries/cubDeviceFind/cubDeviceFind.cu>
- **Pattern**: CUB device-wide search primitives introduced in CCCL 3.3 — `cub::DeviceFind::FindIf` (predicate search) and `LowerBound`/`UpperBound` (parallel binary search) — using the standard two-pass temp-storage idiom
- **Arch**: All
- **Lines**: ~248

```cuda
// Two-pass CUB idiom: query temp storage, allocate, then run
std::size_t temp_bytes = 0;
cub::DeviceFind::FindIf(nullptr, temp_bytes, d_in.begin(), d_out.begin(), predicate, num_items);
thrust::device_vector<std::uint8_t> temp(temp_bytes);
cub::DeviceFind::FindIf(thrust::raw_pointer_cast(temp.data()),
                        temp_bytes, d_in.begin(), d_out.begin(), predicate, num_items);
```

## 6.5 cubDeviceSegmentedScan

- **Path**: `cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu`
- **URL**: <https://github.com/NVIDIA/cuda-samples/blob/master/cpp/4_CUDA_Libraries/cubDeviceSegmentedScan/cubDeviceSegmentedScan.cu>
- **Pattern**: `cub::DeviceSegmentedScan::ExclusiveSum` — per-segment prefix sums over offset-delimited ranges, the primitive behind grouped/windowed reductions (segmented softmax, per-row scan)
- **Arch**: All
- **Lines**: ~188

```cuda
std::size_t temp_bytes = 0;
cub::DeviceSegmentedScan::ExclusiveSum(nullptr, temp_bytes, d_in, d_out,
                                       num_segments, d_offsets, d_offsets + 1, num_items);
// ... allocate temp, rerun with real pointers
```
