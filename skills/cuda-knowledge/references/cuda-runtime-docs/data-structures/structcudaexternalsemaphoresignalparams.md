# 7.26. cudaExternalSemaphoreSignalParams

**Source:** structcudaExternalSemaphoreSignalParams.html


### Public Variables

void * fence

cudaExternalSemaphoreSignalParams::@17::@18 fence

unsigned int flags

cudaExternalSemaphoreSignalParams::@17::@20 keyedMutex

unsigned long long value


### Variables

void * cudaExternalSemaphoreSignalParams::fence


Pointer to NvSciSyncFence. Valid if cudaExternalSemaphoreHandleType is of type cudaExternalSemaphoreHandleTypeNvSciSync.

cudaExternalSemaphoreSignalParams::@17::@18 cudaExternalSemaphoreSignalParams::fence


Parameters for fence objects

unsigned int cudaExternalSemaphoreSignalParams::flags


Only when cudaExternalSemaphoreSignalParams is used to signal a cudaExternalSemaphore_t of type cudaExternalSemaphoreHandleTypeNvSciSync, the valid flag is cudaExternalSemaphoreSignalSkipNvSciBufMemSync: which indicates that while signaling the cudaExternalSemaphore_t, no memory synchronization operations should be performed for any external memory object imported as cudaExternalMemoryHandleTypeNvSciBuf. For all other types of cudaExternalSemaphore_t, flags must be zero.

cudaExternalSemaphoreSignalParams::@17::@20 cudaExternalSemaphoreSignalParams::keyedMutex


Parameters for keyed mutex objects

unsigned long long cudaExternalSemaphoreSignalParams::value


Value of fence to be signaled

* * *
