# 7.42. cudaKernelNodeParamsV2

**Source:** structcudaKernelNodeParamsV2.html


### Public Variables

uint3 blockDim

cudaExecutionContext_t ctx

cudaFunction_t cuFunc

* extra

void * func

enumcudaKernelFunctionType functionType

uint3 gridDim

cudaKernel_t kern

* kernelParams

unsigned int sharedMemBytes


### Variables

uint3 cudaKernelNodeParamsV2::blockDim


Block dimensions

cudaExecutionContext_tcudaKernelNodeParamsV2::ctx


Context in which to run the kernel. If NULL will try to use the current context.

cudaFunction_tcudaKernelNodeParamsV2::cuFunc


functionType = cudaKernelFucntionTypeFunction

* cudaKernelNodeParamsV2::extra


Pointer to kernel arguments in the "extra" format

void * cudaKernelNodeParamsV2::func


functionType = cudaKernelFucntionTypeDevice

enumcudaKernelFunctionTypecudaKernelNodeParamsV2::functionType


Type of handle passed in the func/kern/cuFunc union above

uint3 cudaKernelNodeParamsV2::gridDim


Grid dimensions

cudaKernel_tcudaKernelNodeParamsV2::kern


functionType = cudaKernelFucntionTypeKernel

* cudaKernelNodeParamsV2::kernelParams


Array of pointers to individual kernel arguments

unsigned int cudaKernelNodeParamsV2::sharedMemBytes


Dynamic shared-memory size per thread block in bytes

* * *
