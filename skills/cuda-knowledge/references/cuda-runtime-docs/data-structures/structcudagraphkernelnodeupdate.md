# 7.34. cudaGraphKernelNodeUpdate

**Source:** structcudaGraphKernelNodeUpdate.html


### Public Variables

enumcudaGraphKernelNodeField field

uint3 gridDim

unsigned int isEnabled

cudaGraphDeviceNode_t node

size_t offset

const void * pValue

cudaGraphKernelNodeUpdate::@31::@32 param

size_t size

cudaGraphKernelNodeUpdate::@31 updateData


### Variables

enumcudaGraphKernelNodeFieldcudaGraphKernelNodeUpdate::field


Which type of update to apply. Determines how updateData is interpreted

uint3 cudaGraphKernelNodeUpdate::gridDim


Grid dimensions

unsigned int cudaGraphKernelNodeUpdate::isEnabled


Node enable/disable data. Nonzero if the node should be enabled, 0 if it should be disabled

cudaGraphDeviceNode_tcudaGraphKernelNodeUpdate::node


Node to update

size_t cudaGraphKernelNodeUpdate::offset


Offset into the parameter buffer at which to apply the update

const void * cudaGraphKernelNodeUpdate::pValue


Kernel parameter data to write in

cudaGraphKernelNodeUpdate::@31::@32 cudaGraphKernelNodeUpdate::param


Kernel parameter data

size_t cudaGraphKernelNodeUpdate::size


Number of bytes to update

cudaGraphKernelNodeUpdate::@31 cudaGraphKernelNodeUpdate::updateData


Update data to apply. Which field is used depends on field's value

* * *
