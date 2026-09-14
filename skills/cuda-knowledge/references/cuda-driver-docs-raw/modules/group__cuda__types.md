# 6.1. Data types used by CUDA driver

**Source:** [group__CUDA__TYPES.html](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html)

---

Search In: Entire Site Just This Document clear search search

[ v13.3.1](https://docs.nvidia.com/cuda/index.html "The root of the site.")

[](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)

  * [1\. Difference between the driver and runtime APIs ](https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html#driver-vs-runtime-api)

  * [2\. API synchronization behavior ](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html#api-sync-behavior)

  * [3\. Stream synchronization behavior](https://docs.nvidia.com/cuda/cuda-driver-api/stream-sync-behavior.html#stream-sync-behavior)

  * [4\. Graph object thread safety](https://docs.nvidia.com/cuda/cuda-driver-api/graphs-thread-safety.html#graphs-thread-safety)

  * [5\. Rules for version mixing ](https://docs.nvidia.com/cuda/cuda-driver-api/version-mixing-rules.html#version-mixing-rules)

  * [6\. Modules](https://docs.nvidia.com/cuda/cuda-driver-api/modules.html#modules)

    * [6.1. Data types used by CUDA driver](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES)

    * [6.2. Error Handling](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__ERROR.html#group__CUDA__ERROR)

    * [6.3. Initialization](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__INITIALIZE.html#group__CUDA__INITIALIZE)

    * [6.4. Version Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VERSION.html#group__CUDA__VERSION)

    * [6.5. Device Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE)

    * [6.6. Device Management [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE__DEPRECATED.html#group__CUDA__DEVICE__DEPRECATED)

    * [6.7. Primary Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PRIMARY__CTX.html#group__CUDA__PRIMARY__CTX)

    * [6.8. Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html#group__CUDA__CTX)

    * [6.9. Context Management [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX__DEPRECATED.html#group__CUDA__CTX__DEPRECATED)

    * [6.10. Module Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html#group__CUDA__MODULE)

    * [6.11. Module Management [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE__DEPRECATED.html#group__CUDA__MODULE__DEPRECATED)

    * [6.12. Library Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY)

    * [6.13. Memory Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM)

    * [6.14. Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA)

    * [6.15. Stream Ordered Memory Allocator](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MALLOC__ASYNC.html#group__CUDA__MALLOC__ASYNC)

    * [6.16. Multicast Object Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MULTICAST.html#group__CUDA__MULTICAST)

    * [6.17. Logical Endpoint](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LOGICAL__ENDPOINT.html#group__CUDA__LOGICAL__ENDPOINT)

    * [6.18. Unified Addressing](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__UNIFIED.html#group__CUDA__UNIFIED)

    * [6.19. Stream Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM)

    * [6.20. Event Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html#group__CUDA__EVENT)

    * [6.21. External Resource Interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXTRES__INTEROP.html#group__CUDA__EXTRES__INTEROP)

    * [6.22. Stream Memory Operations](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP)

    * [6.23. Execution Control](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC)

    * [6.24. Execution Control [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC__DEPRECATED.html#group__CUDA__EXEC__DEPRECATED)

    * [6.25. Graph Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH)

    * [6.26. Occupancy](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__OCCUPANCY.html#group__CUDA__OCCUPANCY)

    * [6.27. Texture Reference Management [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXREF__DEPRECATED.html#group__CUDA__TEXREF__DEPRECATED)

    * [6.28. Surface Reference Management [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__SURFREF__DEPRECATED.html#group__CUDA__SURFREF__DEPRECATED)

    * [6.29. Texture Object Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXOBJECT.html#group__CUDA__TEXOBJECT)

    * [6.30. Surface Object Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__SURFOBJECT.html#group__CUDA__SURFOBJECT)

    * [6.31. Tensor Map Object Managment](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY)

    * [6.32. Peer Context Memory Access](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PEER__ACCESS.html#group__CUDA__PEER__ACCESS)

    * [6.33. Graphics Interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPHICS.html#group__CUDA__GRAPHICS)

    * [6.34. Driver Entry Point Access](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DRIVER__ENTRY__POINT.html#group__CUDA__DRIVER__ENTRY__POINT)

    * [6.35. Coredump Attributes Control API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__COREDUMP.html#group__CUDA__COREDUMP)

    * [6.36. Green Contexts](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html#group__CUDA__GREEN__CONTEXTS)

    * [6.37. Error Log Management Functions](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LOGS.html#group__CUDA__LOGS)

    * [6.38. CUDA Checkpointing](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CHECKPOINT.html#group__CUDA__CHECKPOINT)

    * [6.39. Profiler Control [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PROFILER__DEPRECATED.html#group__CUDA__PROFILER__DEPRECATED)

    * [6.40. Profiler Control](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PROFILER.html#group__CUDA__PROFILER)

    * [6.41. OpenGL Interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GL.html#group__CUDA__GL)

      * [6.41.1. OpenGL Interoperability [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GL__DEPRECATED.html#group__CUDA__GL__DEPRECATED)

    * [6.42. Direct3D 9 Interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__D3D9.html#group__CUDA__D3D9)

      * [6.42.1. Direct3D 9 Interoperability [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__D3D9__DEPRECATED.html#group__CUDA__D3D9__DEPRECATED)

    * [6.43. Direct3D 10 Interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__D3D10.html#group__CUDA__D3D10)

      * [6.43.1. Direct3D 10 Interoperability [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__D3D10__DEPRECATED.html#group__CUDA__D3D10__DEPRECATED)

    * [6.44. Direct3D 11 Interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__D3D11.html#group__CUDA__D3D11)

      * [6.44.1. Direct3D 11 Interoperability [DEPRECATED]](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__D3D11__DEPRECATED.html#group__CUDA__D3D11__DEPRECATED)

    * [6.45. VDPAU Interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VDPAU.html#group__CUDA__VDPAU)

    * [6.46. EGL Interoperability](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EGL.html#group__CUDA__EGL)

  * [7\. Data Structures](https://docs.nvidia.com/cuda/cuda-driver-api/annotated.html#annotated)

    * [7.1. CU_DEV_SM_RESOURCE_GROUP_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS)

    * [7.2. CUaccessPolicyWindow_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUaccessPolicyWindow__v1.html#structCUaccessPolicyWindow__v1)

    * [7.3. CUarrayMapInfo_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUarrayMapInfo__v1.html#structCUarrayMapInfo__v1)

    * [7.4. CUasyncNotificationInfo](https://docs.nvidia.com/cuda/cuda-driver-api/structCUasyncNotificationInfo.html#structCUasyncNotificationInfo)

    * [7.5. CUcheckpointCheckpointArgs](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointCheckpointArgs.html#structCUcheckpointCheckpointArgs)

    * [7.6. CUcheckpointGpuPair](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointGpuPair.html#structCUcheckpointGpuPair)

    * [7.7. CUcheckpointLockArgs](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointLockArgs.html#structCUcheckpointLockArgs)

    * [7.8. CUcheckpointRestoreArgs](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointRestoreArgs.html#structCUcheckpointRestoreArgs)

    * [7.9. CUcheckpointUnlockArgs](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointUnlockArgs.html#structCUcheckpointUnlockArgs)

    * [7.10. CUctxCigParam](https://docs.nvidia.com/cuda/cuda-driver-api/structCUctxCigParam.html#structCUctxCigParam)

    * [7.11. CUctxCreateParams](https://docs.nvidia.com/cuda/cuda-driver-api/structCUctxCreateParams.html#structCUctxCreateParams)

    * [7.12. CUDA_ARRAY3D_DESCRIPTOR_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY3D__DESCRIPTOR__v2.html#structCUDA__ARRAY3D__DESCRIPTOR__v2)

    * [7.13. CUDA_ARRAY_DESCRIPTOR_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__DESCRIPTOR__v2.html#structCUDA__ARRAY__DESCRIPTOR__v2)

    * [7.14. CUDA_ARRAY_MEMORY_REQUIREMENTS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__MEMORY__REQUIREMENTS__v1.html#structCUDA__ARRAY__MEMORY__REQUIREMENTS__v1)

    * [7.15. CUDA_ARRAY_SPARSE_PROPERTIES_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__SPARSE__PROPERTIES__v1.html#structCUDA__ARRAY__SPARSE__PROPERTIES__v1)

    * [7.16. CUDA_BATCH_MEM_OP_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__BATCH__MEM__OP__NODE__PARAMS__v1.html#structCUDA__BATCH__MEM__OP__NODE__PARAMS__v1)

    * [7.17. CUDA_BATCH_MEM_OP_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__BATCH__MEM__OP__NODE__PARAMS__v2.html#structCUDA__BATCH__MEM__OP__NODE__PARAMS__v2)

    * [7.18. CUDA_CHILD_GRAPH_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__CHILD__GRAPH__NODE__PARAMS.html#structCUDA__CHILD__GRAPH__NODE__PARAMS)

    * [7.19. CUDA_CONDITIONAL_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__CONDITIONAL__NODE__PARAMS.html#structCUDA__CONDITIONAL__NODE__PARAMS)

    * [7.20. CUDA_EVENT_RECORD_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EVENT__RECORD__NODE__PARAMS.html#structCUDA__EVENT__RECORD__NODE__PARAMS)

    * [7.21. CUDA_EVENT_WAIT_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EVENT__WAIT__NODE__PARAMS.html#structCUDA__EVENT__WAIT__NODE__PARAMS)

    * [7.22. CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v1.html#structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v1)

    * [7.23. CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v2.html#structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v2)

    * [7.24. CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v1.html#structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v1)

    * [7.25. CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v2.html#structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v2)

    * [7.26. CUDA_EXTERNAL_MEMORY_BUFFER_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__BUFFER__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__BUFFER__DESC__v1)

    * [7.27. CUDA_EXTERNAL_MEMORY_HANDLE_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__HANDLE__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__HANDLE__DESC__v1)

    * [7.28. CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__MIPMAPPED__ARRAY__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__MIPMAPPED__ARRAY__DESC__v1)

    * [7.29. CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__HANDLE__DESC__v1.html#structCUDA__EXTERNAL__SEMAPHORE__HANDLE__DESC__v1)

    * [7.30. CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__SIGNAL__PARAMS__v1.html#structCUDA__EXTERNAL__SEMAPHORE__SIGNAL__PARAMS__v1)

    * [7.31. CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__WAIT__PARAMS__v1.html#structCUDA__EXTERNAL__SEMAPHORE__WAIT__PARAMS__v1)

    * [7.32. CUDA_GRAPH_INSTANTIATE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__GRAPH__INSTANTIATE__PARAMS.html#structCUDA__GRAPH__INSTANTIATE__PARAMS)

    * [7.33. CUDA_HOST_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__HOST__NODE__PARAMS__v1.html#structCUDA__HOST__NODE__PARAMS__v1)

    * [7.34. CUDA_HOST_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__HOST__NODE__PARAMS__v2.html#structCUDA__HOST__NODE__PARAMS__v2)

    * [7.35. CUDA_KERNEL_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v1.html#structCUDA__KERNEL__NODE__PARAMS__v1)

    * [7.36. CUDA_KERNEL_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v2.html#structCUDA__KERNEL__NODE__PARAMS__v2)

    * [7.37. CUDA_KERNEL_NODE_PARAMS_v3](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v3.html#structCUDA__KERNEL__NODE__PARAMS__v3)

    * [7.38. CUDA_LAUNCH_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__LAUNCH__PARAMS__v1.html#structCUDA__LAUNCH__PARAMS__v1)

    * [7.39. CUDA_MEM_ALLOC_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__ALLOC__NODE__PARAMS__v1.html#structCUDA__MEM__ALLOC__NODE__PARAMS__v1)

    * [7.40. CUDA_MEM_ALLOC_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__ALLOC__NODE__PARAMS__v2.html#structCUDA__MEM__ALLOC__NODE__PARAMS__v2)

    * [7.41. CUDA_MEM_FREE_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__FREE__NODE__PARAMS.html#structCUDA__MEM__FREE__NODE__PARAMS)

    * [7.42. CUDA_MEMCPY2D_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY2D__v2.html#structCUDA__MEMCPY2D__v2)

    * [7.43. CUDA_MEMCPY3D_PEER_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY3D__PEER__v1.html#structCUDA__MEMCPY3D__PEER__v1)

    * [7.44. CUDA_MEMCPY3D_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY3D__v2.html#structCUDA__MEMCPY3D__v2)

    * [7.45. CUDA_MEMCPY_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY__NODE__PARAMS.html#structCUDA__MEMCPY__NODE__PARAMS)

    * [7.46. CUDA_MEMSET_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMSET__NODE__PARAMS__v1.html#structCUDA__MEMSET__NODE__PARAMS__v1)

    * [7.47. CUDA_MEMSET_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMSET__NODE__PARAMS__v2.html#structCUDA__MEMSET__NODE__PARAMS__v2)

    * [7.48. CUDA_POINTER_ATTRIBUTE_P2P_TOKENS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__POINTER__ATTRIBUTE__P2P__TOKENS__v1.html#structCUDA__POINTER__ATTRIBUTE__P2P__TOKENS__v1)

    * [7.49. CUDA_RESOURCE_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__RESOURCE__DESC__v1.html#structCUDA__RESOURCE__DESC__v1)

    * [7.50. CUDA_RESOURCE_VIEW_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__RESOURCE__VIEW__DESC__v1.html#structCUDA__RESOURCE__VIEW__DESC__v1)

    * [7.51. CUDA_TEXTURE_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__TEXTURE__DESC__v1.html#structCUDA__TEXTURE__DESC__v1)

    * [7.52. CUdevprop_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUdevprop__v1.html#structCUdevprop__v1)

    * [7.53. CUdevResource](https://docs.nvidia.com/cuda/cuda-driver-api/structCUdevResource.html#structCUdevResource)

    * [7.54. CUdevSmResource](https://docs.nvidia.com/cuda/cuda-driver-api/structCUdevSmResource.html#structCUdevSmResource)

    * [7.55. CUdevWorkqueueConfigResource](https://docs.nvidia.com/cuda/cuda-driver-api/structCUdevWorkqueueConfigResource.html#structCUdevWorkqueueConfigResource)

    * [7.56. CUdevWorkqueueResource](https://docs.nvidia.com/cuda/cuda-driver-api/structCUdevWorkqueueResource.html#structCUdevWorkqueueResource)

    * [7.57. CUeglFrame_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUeglFrame__v1.html#structCUeglFrame__v1)

    * [7.58. CUexecAffinityParam_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUexecAffinityParam__v1.html#structCUexecAffinityParam__v1)

    * [7.59. CUexecAffinitySmCount_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUexecAffinitySmCount__v1.html#structCUexecAffinitySmCount__v1)

    * [7.60. CUextent3D_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUextent3D__v1.html#structCUextent3D__v1)

    * [7.61. CUgraphEdgeData](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphEdgeData.html#structCUgraphEdgeData)

    * [7.62. CUgraphExecUpdateResultInfo_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphExecUpdateResultInfo__v1.html#structCUgraphExecUpdateResultInfo__v1)

    * [7.63. CUgraphNodeParams](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphNodeParams.html#structCUgraphNodeParams)

    * [7.64. CUipcEventHandle_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUipcEventHandle__v1.html#structCUipcEventHandle__v1)

    * [7.65. CUipcMemHandle_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUipcMemHandle__v1.html#structCUipcMemHandle__v1)

    * [7.66. CUlaunchAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchAttribute.html#structCUlaunchAttribute)

    * [7.67. CUlaunchAttributeValue](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue)

    * [7.68. CUlaunchConfig](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchConfig.html#structCUlaunchConfig)

    * [7.69. CUlaunchMemSyncDomainMap](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchMemSyncDomainMap.html#structCUlaunchMemSyncDomainMap)

    * [7.70. CUlogicalEndpointFabricHandle](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlogicalEndpointFabricHandle.html#structCUlogicalEndpointFabricHandle)

    * [7.71. CUlogicalEndpointProp](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlogicalEndpointProp.html#structCUlogicalEndpointProp)

    * [7.72. CUmemAccessDesc_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemAccessDesc__v1.html#structCUmemAccessDesc__v1)

    * [7.73. CUmemAllocationProp_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemAllocationProp__v1.html#structCUmemAllocationProp__v1)

    * [7.74. CUmemcpy3DOperand_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemcpy3DOperand__v1.html#structCUmemcpy3DOperand__v1)

    * [7.75. CUmemcpyAttributes_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemcpyAttributes__v1.html#structCUmemcpyAttributes__v1)

    * [7.76. CUmemDecompressParams](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemDecompressParams.html#structCUmemDecompressParams)

    * [7.77. CUmemFabricHandle_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemFabricHandle__v1.html#structCUmemFabricHandle__v1)

    * [7.78. CUmemLocation_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemLocation__v1.html#structCUmemLocation__v1)

    * [7.79. CUmemPoolProps_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemPoolProps__v1.html#structCUmemPoolProps__v1)

    * [7.80. CUmemPoolPtrExportData_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemPoolPtrExportData__v1.html#structCUmemPoolPtrExportData__v1)

    * [7.81. CUmulticastObjectProp_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmulticastObjectProp__v1.html#structCUmulticastObjectProp__v1)

    * [7.82. CUoffset3D_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUoffset3D__v1.html#structCUoffset3D__v1)

    * [7.83. CUstreamBatchMemOpParams_v1](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUstreamBatchMemOpParams__v1.html#unionCUstreamBatchMemOpParams__v1)

    * [7.84. CUstreamCigCaptureParams](https://docs.nvidia.com/cuda/cuda-driver-api/structCUstreamCigCaptureParams.html#structCUstreamCigCaptureParams)

    * [7.85. CUstreamCigParam](https://docs.nvidia.com/cuda/cuda-driver-api/structCUstreamCigParam.html#structCUstreamCigParam)

    * [7.86. CUtensorMap](https://docs.nvidia.com/cuda/cuda-driver-api/structCUtensorMap.html#structCUtensorMap)

  * [8\. Data Fields](https://docs.nvidia.com/cuda/cuda-driver-api/functions.html#functions)

  * [9\. Deprecated List](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated)


## Search Results


[< Previous](https://docs.nvidia.com/cuda/cuda-driver-api/modules.html) | [Next >](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__ERROR.html)

CUDA Driver API ([PDF](https://docs.nvidia.com/cuda/pdf/CUDA_Driver_API.pdf)) \- v13.3.1 ([older](https://developer.nvidia.com/cuda-toolkit-archive)) \- Last updated June 29, 2026 \- [Send Feedback](mailto:CUDAIssues@nvidia.com?subject=CUDA%20Toolkit%20Documentation%20Feedback:%20CUDA%20Driver%20API)

## 6.1. Data types used by CUDA driver

### Classes

struct 

[CUDA_ARRAY3D_DESCRIPTOR_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY3D__DESCRIPTOR__v2.html#structCUDA__ARRAY3D__DESCRIPTOR__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY3D__DESCRIPTOR__v2.html#structCUDA__ARRAY3D__DESCRIPTOR__v2)
struct 

[CUDA_ARRAY_DESCRIPTOR_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__DESCRIPTOR__v2.html#structCUDA__ARRAY__DESCRIPTOR__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__DESCRIPTOR__v2.html#structCUDA__ARRAY__DESCRIPTOR__v2)
struct 

[CUDA_ARRAY_MEMORY_REQUIREMENTS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__MEMORY__REQUIREMENTS__v1.html#structCUDA__ARRAY__MEMORY__REQUIREMENTS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__MEMORY__REQUIREMENTS__v1.html#structCUDA__ARRAY__MEMORY__REQUIREMENTS__v1)
struct 

[CUDA_ARRAY_SPARSE_PROPERTIES_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__SPARSE__PROPERTIES__v1.html#structCUDA__ARRAY__SPARSE__PROPERTIES__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__ARRAY__SPARSE__PROPERTIES__v1.html#structCUDA__ARRAY__SPARSE__PROPERTIES__v1)
struct 

[CUDA_BATCH_MEM_OP_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__BATCH__MEM__OP__NODE__PARAMS__v1.html#structCUDA__BATCH__MEM__OP__NODE__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__BATCH__MEM__OP__NODE__PARAMS__v1.html#structCUDA__BATCH__MEM__OP__NODE__PARAMS__v1)
struct 

[CUDA_BATCH_MEM_OP_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__BATCH__MEM__OP__NODE__PARAMS__v2.html#structCUDA__BATCH__MEM__OP__NODE__PARAMS__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__BATCH__MEM__OP__NODE__PARAMS__v2.html#structCUDA__BATCH__MEM__OP__NODE__PARAMS__v2)
struct 

[CUDA_CHILD_GRAPH_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__CHILD__GRAPH__NODE__PARAMS.html#structCUDA__CHILD__GRAPH__NODE__PARAMS)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__CHILD__GRAPH__NODE__PARAMS.html#structCUDA__CHILD__GRAPH__NODE__PARAMS)
struct 

[CUDA_CONDITIONAL_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__CONDITIONAL__NODE__PARAMS.html#structCUDA__CONDITIONAL__NODE__PARAMS)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__CONDITIONAL__NODE__PARAMS.html#structCUDA__CONDITIONAL__NODE__PARAMS)
struct 

[CUDA_EVENT_RECORD_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EVENT__RECORD__NODE__PARAMS.html#structCUDA__EVENT__RECORD__NODE__PARAMS)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EVENT__RECORD__NODE__PARAMS.html#structCUDA__EVENT__RECORD__NODE__PARAMS)
struct 

[CUDA_EVENT_WAIT_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EVENT__WAIT__NODE__PARAMS.html#structCUDA__EVENT__WAIT__NODE__PARAMS)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EVENT__WAIT__NODE__PARAMS.html#structCUDA__EVENT__WAIT__NODE__PARAMS)
struct 

[CUDA_EXTERNAL_MEMORY_BUFFER_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__BUFFER__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__BUFFER__DESC__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__BUFFER__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__BUFFER__DESC__v1)
struct 

[CUDA_EXTERNAL_MEMORY_HANDLE_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__HANDLE__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__HANDLE__DESC__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__HANDLE__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__HANDLE__DESC__v1)
struct 

[CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__MIPMAPPED__ARRAY__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__MIPMAPPED__ARRAY__DESC__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__MEMORY__MIPMAPPED__ARRAY__DESC__v1.html#structCUDA__EXTERNAL__MEMORY__MIPMAPPED__ARRAY__DESC__v1)
struct 

[CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__HANDLE__DESC__v1.html#structCUDA__EXTERNAL__SEMAPHORE__HANDLE__DESC__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__HANDLE__DESC__v1.html#structCUDA__EXTERNAL__SEMAPHORE__HANDLE__DESC__v1)
struct 

[CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__SIGNAL__PARAMS__v1.html#structCUDA__EXTERNAL__SEMAPHORE__SIGNAL__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__SIGNAL__PARAMS__v1.html#structCUDA__EXTERNAL__SEMAPHORE__SIGNAL__PARAMS__v1)
struct 

[CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__WAIT__PARAMS__v1.html#structCUDA__EXTERNAL__SEMAPHORE__WAIT__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXTERNAL__SEMAPHORE__WAIT__PARAMS__v1.html#structCUDA__EXTERNAL__SEMAPHORE__WAIT__PARAMS__v1)
struct 

[CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v1.html#structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v1.html#structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v1)
struct 

[CUDA_EXT_SEM_SIGNAL_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v2.html#structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v2.html#structCUDA__EXT__SEM__SIGNAL__NODE__PARAMS__v2)
struct 

[CUDA_EXT_SEM_WAIT_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v1.html#structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v1.html#structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v1)
struct 

[CUDA_EXT_SEM_WAIT_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v2.html#structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v2.html#structCUDA__EXT__SEM__WAIT__NODE__PARAMS__v2)
struct 

[CUDA_GRAPH_INSTANTIATE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__GRAPH__INSTANTIATE__PARAMS.html#structCUDA__GRAPH__INSTANTIATE__PARAMS)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__GRAPH__INSTANTIATE__PARAMS.html#structCUDA__GRAPH__INSTANTIATE__PARAMS)
struct 

[CUDA_HOST_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__HOST__NODE__PARAMS__v1.html#structCUDA__HOST__NODE__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__HOST__NODE__PARAMS__v1.html#structCUDA__HOST__NODE__PARAMS__v1)
struct 

[CUDA_HOST_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__HOST__NODE__PARAMS__v2.html#structCUDA__HOST__NODE__PARAMS__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__HOST__NODE__PARAMS__v2.html#structCUDA__HOST__NODE__PARAMS__v2)
struct 

[CUDA_KERNEL_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v1.html#structCUDA__KERNEL__NODE__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v1.html#structCUDA__KERNEL__NODE__PARAMS__v1)
struct 

[CUDA_KERNEL_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v2.html#structCUDA__KERNEL__NODE__PARAMS__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v2.html#structCUDA__KERNEL__NODE__PARAMS__v2)
struct 

[CUDA_KERNEL_NODE_PARAMS_v3](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v3.html#structCUDA__KERNEL__NODE__PARAMS__v3)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__KERNEL__NODE__PARAMS__v3.html#structCUDA__KERNEL__NODE__PARAMS__v3)
struct 

[CUDA_LAUNCH_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__LAUNCH__PARAMS__v1.html#structCUDA__LAUNCH__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__LAUNCH__PARAMS__v1.html#structCUDA__LAUNCH__PARAMS__v1)
struct 

[CUDA_MEMCPY2D_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY2D__v2.html#structCUDA__MEMCPY2D__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY2D__v2.html#structCUDA__MEMCPY2D__v2)
struct 

[CUDA_MEMCPY3D_PEER_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY3D__PEER__v1.html#structCUDA__MEMCPY3D__PEER__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY3D__PEER__v1.html#structCUDA__MEMCPY3D__PEER__v1)
struct 

[CUDA_MEMCPY3D_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY3D__v2.html#structCUDA__MEMCPY3D__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY3D__v2.html#structCUDA__MEMCPY3D__v2)
struct 

[CUDA_MEMCPY_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY__NODE__PARAMS.html#structCUDA__MEMCPY__NODE__PARAMS)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMCPY__NODE__PARAMS.html#structCUDA__MEMCPY__NODE__PARAMS)
struct 

[CUDA_MEMSET_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMSET__NODE__PARAMS__v1.html#structCUDA__MEMSET__NODE__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMSET__NODE__PARAMS__v1.html#structCUDA__MEMSET__NODE__PARAMS__v1)
struct 

[CUDA_MEMSET_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMSET__NODE__PARAMS__v2.html#structCUDA__MEMSET__NODE__PARAMS__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEMSET__NODE__PARAMS__v2.html#structCUDA__MEMSET__NODE__PARAMS__v2)
struct 

[CUDA_MEM_ALLOC_NODE_PARAMS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__ALLOC__NODE__PARAMS__v1.html#structCUDA__MEM__ALLOC__NODE__PARAMS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__ALLOC__NODE__PARAMS__v1.html#structCUDA__MEM__ALLOC__NODE__PARAMS__v1)
struct 

[CUDA_MEM_ALLOC_NODE_PARAMS_v2](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__ALLOC__NODE__PARAMS__v2.html#structCUDA__MEM__ALLOC__NODE__PARAMS__v2)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__ALLOC__NODE__PARAMS__v2.html#structCUDA__MEM__ALLOC__NODE__PARAMS__v2)
struct 

[CUDA_MEM_FREE_NODE_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__FREE__NODE__PARAMS.html#structCUDA__MEM__FREE__NODE__PARAMS)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__MEM__FREE__NODE__PARAMS.html#structCUDA__MEM__FREE__NODE__PARAMS)
struct 

[CUDA_POINTER_ATTRIBUTE_P2P_TOKENS_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__POINTER__ATTRIBUTE__P2P__TOKENS__v1.html#structCUDA__POINTER__ATTRIBUTE__P2P__TOKENS__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__POINTER__ATTRIBUTE__P2P__TOKENS__v1.html#structCUDA__POINTER__ATTRIBUTE__P2P__TOKENS__v1)
struct 

[CUDA_RESOURCE_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__RESOURCE__DESC__v1.html#structCUDA__RESOURCE__DESC__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__RESOURCE__DESC__v1.html#structCUDA__RESOURCE__DESC__v1)
struct 

[CUDA_RESOURCE_VIEW_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__RESOURCE__VIEW__DESC__v1.html#structCUDA__RESOURCE__VIEW__DESC__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__RESOURCE__VIEW__DESC__v1.html#structCUDA__RESOURCE__VIEW__DESC__v1)
struct 

[CUDA_TEXTURE_DESC_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__TEXTURE__DESC__v1.html#structCUDA__TEXTURE__DESC__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUDA__TEXTURE__DESC__v1.html#structCUDA__TEXTURE__DESC__v1)
struct 

[CUaccessPolicyWindow_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUaccessPolicyWindow__v1.html#structCUaccessPolicyWindow__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUaccessPolicyWindow__v1.html#structCUaccessPolicyWindow__v1)
struct 

[CUarrayMapInfo_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUarrayMapInfo__v1.html#structCUarrayMapInfo__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUarrayMapInfo__v1.html#structCUarrayMapInfo__v1)
struct 

[CUasyncNotificationInfo](https://docs.nvidia.com/cuda/cuda-driver-api/structCUasyncNotificationInfo.html#structCUasyncNotificationInfo)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUasyncNotificationInfo.html#structCUasyncNotificationInfo)
struct 

[CUcheckpointCheckpointArgs](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointCheckpointArgs.html#structCUcheckpointCheckpointArgs)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointCheckpointArgs.html#structCUcheckpointCheckpointArgs)
struct 

[CUcheckpointGpuPair](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointGpuPair.html#structCUcheckpointGpuPair)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointGpuPair.html#structCUcheckpointGpuPair)
struct 

[CUcheckpointLockArgs](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointLockArgs.html#structCUcheckpointLockArgs)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointLockArgs.html#structCUcheckpointLockArgs)
struct 

[CUcheckpointRestoreArgs](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointRestoreArgs.html#structCUcheckpointRestoreArgs)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointRestoreArgs.html#structCUcheckpointRestoreArgs)
struct 

[CUcheckpointUnlockArgs](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointUnlockArgs.html#structCUcheckpointUnlockArgs)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUcheckpointUnlockArgs.html#structCUcheckpointUnlockArgs)
struct 

[CUctxCigParam](https://docs.nvidia.com/cuda/cuda-driver-api/structCUctxCigParam.html#structCUctxCigParam)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUctxCigParam.html#structCUctxCigParam)
struct 

[CUctxCreateParams](https://docs.nvidia.com/cuda/cuda-driver-api/structCUctxCreateParams.html#structCUctxCreateParams)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUctxCreateParams.html#structCUctxCreateParams)
struct 

[CUdevprop_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUdevprop__v1.html#structCUdevprop__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUdevprop__v1.html#structCUdevprop__v1)
struct 

[CUeglFrame_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUeglFrame__v1.html#structCUeglFrame__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUeglFrame__v1.html#structCUeglFrame__v1)
struct 

[CUexecAffinityParam_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUexecAffinityParam__v1.html#structCUexecAffinityParam__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUexecAffinityParam__v1.html#structCUexecAffinityParam__v1)
struct 

[CUexecAffinitySmCount_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUexecAffinitySmCount__v1.html#structCUexecAffinitySmCount__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUexecAffinitySmCount__v1.html#structCUexecAffinitySmCount__v1)
struct 

[CUextent3D_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUextent3D__v1.html#structCUextent3D__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUextent3D__v1.html#structCUextent3D__v1)
struct 

[CUgraphEdgeData](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphEdgeData.html#structCUgraphEdgeData)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphEdgeData.html#structCUgraphEdgeData)
struct 

[CUgraphExecUpdateResultInfo_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphExecUpdateResultInfo__v1.html#structCUgraphExecUpdateResultInfo__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphExecUpdateResultInfo__v1.html#structCUgraphExecUpdateResultInfo__v1)
struct 

[CUgraphNodeParams](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphNodeParams.html#structCUgraphNodeParams)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphNodeParams.html#structCUgraphNodeParams)
struct 

[CUipcEventHandle_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUipcEventHandle__v1.html#structCUipcEventHandle__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUipcEventHandle__v1.html#structCUipcEventHandle__v1)
struct 

[CUipcMemHandle_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUipcMemHandle__v1.html#structCUipcMemHandle__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUipcMemHandle__v1.html#structCUipcMemHandle__v1)
struct 

[CUlaunchAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchAttribute.html#structCUlaunchAttribute)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchAttribute.html#structCUlaunchAttribute)
union 

[CUlaunchAttributeValue](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue)
struct 

[CUlaunchConfig](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchConfig.html#structCUlaunchConfig)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchConfig.html#structCUlaunchConfig)
struct 

[CUlaunchMemSyncDomainMap](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchMemSyncDomainMap.html#structCUlaunchMemSyncDomainMap)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchMemSyncDomainMap.html#structCUlaunchMemSyncDomainMap)
struct 

[CUmemAccessDesc_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemAccessDesc__v1.html#structCUmemAccessDesc__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemAccessDesc__v1.html#structCUmemAccessDesc__v1)
struct 

[CUmemAllocationProp_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemAllocationProp__v1.html#structCUmemAllocationProp__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemAllocationProp__v1.html#structCUmemAllocationProp__v1)
struct 

[CUmemFabricHandle_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemFabricHandle__v1.html#structCUmemFabricHandle__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemFabricHandle__v1.html#structCUmemFabricHandle__v1)
struct 

[CUmemLocation_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemLocation__v1.html#structCUmemLocation__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemLocation__v1.html#structCUmemLocation__v1)
struct 

[CUmemPoolProps_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemPoolProps__v1.html#structCUmemPoolProps__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemPoolProps__v1.html#structCUmemPoolProps__v1)
struct 

[CUmemPoolPtrExportData_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemPoolPtrExportData__v1.html#structCUmemPoolPtrExportData__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemPoolPtrExportData__v1.html#structCUmemPoolPtrExportData__v1)
struct 

[CUmemcpy3DOperand_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemcpy3DOperand__v1.html#structCUmemcpy3DOperand__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemcpy3DOperand__v1.html#structCUmemcpy3DOperand__v1)
struct 

[CUmemcpyAttributes_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemcpyAttributes__v1.html#structCUmemcpyAttributes__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmemcpyAttributes__v1.html#structCUmemcpyAttributes__v1)
struct 

[CUmulticastObjectProp_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmulticastObjectProp__v1.html#structCUmulticastObjectProp__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUmulticastObjectProp__v1.html#structCUmulticastObjectProp__v1)
struct 

[CUoffset3D_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUoffset3D__v1.html#structCUoffset3D__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUoffset3D__v1.html#structCUoffset3D__v1)
union 

[CUstreamBatchMemOpParams_v1](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUstreamBatchMemOpParams__v1.html#unionCUstreamBatchMemOpParams__v1)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUstreamBatchMemOpParams__v1.html#unionCUstreamBatchMemOpParams__v1)
struct 

[CUstreamCigCaptureParams](https://docs.nvidia.com/cuda/cuda-driver-api/structCUstreamCigCaptureParams.html#structCUstreamCigCaptureParams)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUstreamCigCaptureParams.html#structCUstreamCigCaptureParams)
struct 

[CUstreamCigParam](https://docs.nvidia.com/cuda/cuda-driver-api/structCUstreamCigParam.html#structCUstreamCigParam)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUstreamCigParam.html#structCUstreamCigParam)
struct 

[CUtensorMap](https://docs.nvidia.com/cuda/cuda-driver-api/structCUtensorMap.html#structCUtensorMap)

    [](https://docs.nvidia.com/cuda/cuda-driver-api/structCUtensorMap.html#structCUtensorMap)

### Defines

#define [CUDA_ARRAY3D_2DARRAY](#group__CUDA__TYPES_1g2a94f4b9c015417866323e6de0a33cc7) 0x01
    
#define [CUDA_ARRAY3D_COLOR_ATTACHMENT](#group__CUDA__TYPES_1g26e6ae0e2d1dcef8205a840ebc193022) 0x20
    
#define [CUDA_ARRAY3D_CUBEMAP](#group__CUDA__TYPES_1gfce9ad9aa3df839571b84b47febfb7ae) 0x04
    
#define [CUDA_ARRAY3D_DEFERRED_MAPPING](#group__CUDA__TYPES_1g854c29dbc47d04a4e42863cb87487d55) 0x80
    
#define [CUDA_ARRAY3D_DEPTH_TEXTURE](#group__CUDA__TYPES_1g736b87daaca88e6f4abf2e789395dc60) 0x10
    
#define [CUDA_ARRAY3D_LAYERED](#group__CUDA__TYPES_1ge4adf555c51852623a3dea962ab8ee85) 0x01
    
#define [CUDA_ARRAY3D_SPARSE](#group__CUDA__TYPES_1g8e13c9d3ef98d1f3dce95901a115abc2) 0x40
    
#define [CUDA_ARRAY3D_SURFACE_LDST](#group__CUDA__TYPES_1g7287c43cacf1ed05865d6bcad1a23cd9) 0x02
    
#define [CUDA_ARRAY3D_TEXTURE_GATHER](#group__CUDA__TYPES_1g0c929c92a91f4d9f9f49bae0131a6ccf) 0x08
    
#define [CUDA_ARRAY3D_VIDEO_ENCODE_DECODE](#group__CUDA__TYPES_1g3712e55d375dab7b48af32c2a7ffffb2) 0x100
    
#define [CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_POST_LAUNCH_SYNC](#group__CUDA__TYPES_1gb46080444b8784713763d4d0dc4e1c90) 0x02
    
#define [CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_PRE_LAUNCH_SYNC](#group__CUDA__TYPES_1g14fbb447864d154bdd6d82a7af51c5ab) 0x01
    
#define [CUDA_EGL_INFINITE_TIMEOUT](#group__CUDA__TYPES_1g71b9a58998751468a873848efd699af3) 0xFFFFFFFF
    
#define [CUDA_EXTERNAL_MEMORY_DEDICATED](#group__CUDA__TYPES_1g7a3c833643e392f32a52c131aa87ccac) 0x1
    
#define [CUDA_EXTERNAL_SEMAPHORE_SIGNAL_SKIP_NVSCIBUF_MEMSYNC](#group__CUDA__TYPES_1g1a6161a80f60177235f479cd74de7e04) 0x01
    
#define [CUDA_EXTERNAL_SEMAPHORE_WAIT_SKIP_NVSCIBUF_MEMSYNC](#group__CUDA__TYPES_1gf07a1d15f2696b915c068c892e6f1a35) 0x02
    
#define [CUDA_NVSCISYNC_ATTR_SIGNAL](#group__CUDA__TYPES_1g8709811eaf5a7849ad235aae65471a06) 0x1
    
#define [CUDA_NVSCISYNC_ATTR_WAIT](#group__CUDA__TYPES_1gd7a00d09b6061b828e13360b238cf9b4) 0x2
    
#define [CUDA_VERSION](#group__CUDA__TYPES_1g3c09bba9b1547aa69f1e346b82bcdb50) 13030
    
#define [CU_ARRAY_SPARSE_PROPERTIES_SINGLE_MIPTAIL](#group__CUDA__TYPES_1g0dcf4ba7e64caa5c1aa4e88caa7f659a) 0x1
    
#define [CU_DEVICE_CPU](#group__CUDA__TYPES_1g2a24bee5711059aaee8329bdc8799790) ((CUdevice)-1)
    
#define [CU_DEVICE_INVALID](#group__CUDA__TYPES_1gaf8ef1ee21623d3fdc5add5870df97c7) ((CUdevice)-2)
    
#define [CU_GRAPH_COND_ASSIGN_DEFAULT](#group__CUDA__TYPES_1g498d9a8bff1f9894bb91c9512acdd92a) 0x1
    
#define [CU_GRAPH_KERNEL_NODE_PORT_DEFAULT](#group__CUDA__TYPES_1gdbf9fb0120d22d8d27c5a297d45ab73d) 0
    
#define [CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER](#group__CUDA__TYPES_1g2ed63d6106e76f6966b52c6a0814e789) 2
    
#define [CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC](#group__CUDA__TYPES_1g888716de0c02411816a952c8426aef75) 1
    
#define [CU_IPC_HANDLE_SIZE](#group__CUDA__TYPES_1g3ac9bc9744e4b661dfff569637111e3b) 64
    
#define [CU_LAUNCH_KERNEL_REQUIRED_BLOCK_DIM](#group__CUDA__TYPES_1g4ed0b2daa543698a316a6b92b661b853) 1
    
#define [CU_LAUNCH_PARAM_BUFFER_POINTER](#group__CUDA__TYPES_1g36d10d0b40c51372877578a2cffd6acd)
    
#define [CU_LAUNCH_PARAM_BUFFER_POINTER_AS_INT](#group__CUDA__TYPES_1g0f86d010bdca791f8b9e0e1f0a5dcba8) 0x01
    
#define [CU_LAUNCH_PARAM_BUFFER_SIZE](#group__CUDA__TYPES_1gf339c057cd94562ead93a192e11c17e9)
    
#define [CU_LAUNCH_PARAM_BUFFER_SIZE_AS_INT](#group__CUDA__TYPES_1ge10d4042a8544e7690e06f3ea1623810) 0x02
    
#define [CU_LAUNCH_PARAM_END](#group__CUDA__TYPES_1gd5c11cff5adfa5a69d66829399653532)
    
#define [CU_LAUNCH_PARAM_END_AS_INT](#group__CUDA__TYPES_1g07a49752218aaefa41292e71773e862a) 0x00
    
#define [CU_MEMHOSTALLOC_DEVICEMAP](#group__CUDA__TYPES_1g054589ee2a0f188e664d93965d81113d) 0x02
    
#define [CU_MEMHOSTALLOC_PORTABLE](#group__CUDA__TYPES_1g50f4528d46bda58b592551654a7ee0ff) 0x01
    
#define [CU_MEMHOSTALLOC_WRITECOMBINED](#group__CUDA__TYPES_1g7361580951deecace15352c97a210038) 0x04
    
#define [CU_MEMHOSTREGISTER_DEVICEMAP](#group__CUDA__TYPES_1gf1fc8645f0ab5481e7be96c80f6bfa50) 0x02
    
#define [CU_MEMHOSTREGISTER_IOMEMORY](#group__CUDA__TYPES_1g6a86cf1a826f8da5b01f1b5cd8da2bde) 0x04
    
#define [CU_MEMHOSTREGISTER_PORTABLE](#group__CUDA__TYPES_1g4f20a39f0a7bddc8ce7d644327a2e7da) 0x01
    
#define [CU_MEMHOSTREGISTER_READ_ONLY](#group__CUDA__TYPES_1gd870d49634958b801f5c02a6ba459a1a) 0x08
    
#define [CU_MEM_CREATE_USAGE_HW_DECOMPRESS](#group__CUDA__TYPES_1g8b3b5d15c34f384cd3ada57fe8bb4a57) 0x2
    
#define [CU_MEM_CREATE_USAGE_TILE_POOL](#group__CUDA__TYPES_1gb445d91d9773d728b1a9962184c05799) 0x1
    
#define [CU_MEM_POOL_CREATE_USAGE_HW_DECOMPRESS](#group__CUDA__TYPES_1gaba1d50e8fd2014843f97c2758ce9cc9) 0x2
    
#define [CU_PARAM_TR_DEFAULT](#group__CUDA__TYPES_1g3e9be6955a6a5c311ad5ea2debdd6613) -1
    
#define [CU_STREAM_LEGACY](#group__CUDA__TYPES_1ga53e8210837f039dd6434a3a4c3324aa) ((CUstream)0x1)
    
#define [CU_STREAM_PER_THREAD](#group__CUDA__TYPES_1g02e40b82600f62c42ed29abb150f857c) ((CUstream)0x2)
    
#define [CU_TENSOR_MAP_NUM_QWORDS](#group__CUDA__TYPES_1g95ca56705efb20ae69f019ceb84e41f6) 16
    
#define [CU_TRSA_OVERRIDE_FORMAT](#group__CUDA__TYPES_1gf9f0c76f9c215b3bdeca06456bec3e68) 0x01
    
#define [CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION](#group__CUDA__TYPES_1g9512d7fa0ed8a2da30ef6f4ccc61fa4f) 0x20
    
#define [CU_TRSF_NORMALIZED_COORDINATES](#group__CUDA__TYPES_1g7a19eb49fd506ecded6e8f314298d486) 0x02
    
#define [CU_TRSF_READ_AS_INTEGER](#group__CUDA__TYPES_1g6d2387c1b5dd5bc98f5b4c51cefdf41e) 0x01
    
#define [CU_TRSF_SEAMLESS_CUBEMAP](#group__CUDA__TYPES_1g8517a99047de21e19986531ad3958e22) 0x40
    
#define [CU_TRSF_SRGB](#group__CUDA__TYPES_1g3c731d32b804fb0ae34b970efdfaf988) 0x10
    
#define [MAX_PLANES](#group__CUDA__TYPES_1g4269718bae6e29c6059d666ec76df24b) 3
    

### Typedefs

typedef struct [CUaccessPolicyWindow_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUaccessPolicyWindow__v1.html#structCUaccessPolicyWindow__v1) [CUaccessPolicyWindow](#group__CUDA__TYPES_1g1838e6438f39944217e384bf2adad477)
    
typedef CUarray_st * [CUarray](#group__CUDA__TYPES_1gd550651524a56766b60f10f0e7628042)
    
typedef void ( *[CUasyncCallback](#group__CUDA__TYPES_1g466d4731f270b66441a355ddb2c84777) )( CUasyncNotificationInfo*  info, void*  userData,  CUasyncCallbackHandle callback ) 
    
typedef CUasyncCallbackEntry_st * [CUasyncCallbackHandle](#group__CUDA__TYPES_1g0ff5c3d4645d51b02b6d11b8b0c228c5)
    
typedef CUctx_st * [CUcontext](#group__CUDA__TYPES_1gf9f5bd81658f866613785b3a0bb7d7d9)
    
typedef [CUdevice_v1](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g076bf10c9854909b235da7681f3d7ae7) [CUdevice](#group__CUDA__TYPES_1g41ca2a24a242b36ef2ca77330b5fb72a)
    
typedef int [CUdevice_v1](#group__CUDA__TYPES_1g076bf10c9854909b235da7681f3d7ae7)
    
typedef [CUdeviceptr_v2](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gb9e6607b17e7861edc427e4a7070bc3d) [CUdeviceptr](#group__CUDA__TYPES_1g183f7b0d8ad008ea2a5fd552537ace4e)
    
typedef unsigned int [CUdeviceptr_v2](#group__CUDA__TYPES_1gb9e6607b17e7861edc427e4a7070bc3d)
    
typedef CUeglStreamConnection_st * [CUeglStreamConnection](#group__CUDA__TYPES_1g60c595264697050bc2bb8e00cf5f86e7)
    
typedef CUevent_st * [CUevent](#group__CUDA__TYPES_1g6d740185cf0953636d4ae37f68d7559b)
    
typedef struct [CUexecAffinityParam_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUexecAffinityParam__v1.html#structCUexecAffinityParam__v1) [CUexecAffinityParam](#group__CUDA__TYPES_1g4e143c37c68ad44ff2b22922f5cd8341)
    
typedef CUextMemory_st * [CUexternalMemory](#group__CUDA__TYPES_1gc9500ef066876b1186f8a54afff900ba)
    
typedef CUextSemaphore_st * [CUexternalSemaphore](#group__CUDA__TYPES_1g0bc360152166a414e50a5167250552b8)
    
typedef CUfunc_st * [CUfunction](#group__CUDA__TYPES_1gba6128b948022f495706d93bc2cea9c8)
    
typedef CUgraph_st * [CUgraph](#group__CUDA__TYPES_1g69f555c38df5b3fa1ed25efef794739a)
    
typedef cuuint64_t [CUgraphConditionalHandle](#group__CUDA__TYPES_1gf5f0f00dad6aa27aff480400b77f93ee)
    
typedef CUgraphDeviceUpdatableNode_st * [CUgraphDeviceNode](#group__CUDA__TYPES_1g90c635c072ada74bb594cdc06b155b4a)
    
typedef CUgraphExec_st * [CUgraphExec](#group__CUDA__TYPES_1gf0abeceeaa9f0a39592fe36a538ea1f0)
    
typedef CUgraphNode_st * [CUgraphNode](#group__CUDA__TYPES_1gc72514a94dacc85ed0617f979211079c)
    
typedef CUgraphicsResource_st * [CUgraphicsResource](#group__CUDA__TYPES_1gc0c4e1704647178d9c5ba3be46517dcd)
    
typedef CUgreenCtx_st * [CUgreenCtx](#group__CUDA__TYPES_1g453cb79a1ceb13bec502a9c5f06a0268)
    
typedef void(CUDA_CB* [CUhostFn](#group__CUDA__TYPES_1g262cd3570ff5d396db4e3dabede3c355) )( void*  userData ) 
    
typedef CUkern_st * [CUkernel](#group__CUDA__TYPES_1g612028921e5736db673e4307589989ed)
    
typedef CUlib_st * [CUlibrary](#group__CUDA__TYPES_1gb3c679dac8f1ce28d437bedd0fc907d7)
    
typedef CUmemPoolHandle_st * [CUmemoryPool](#group__CUDA__TYPES_1g3b96b1ef79f0cb312b51169e9f50e722)
    
typedef CUmipmappedArray_st * [CUmipmappedArray](#group__CUDA__TYPES_1g96db856ab3d2940fb694ce4501d9b583)
    
typedef CUmod_st * [CUmodule](#group__CUDA__TYPES_1g9e4ef4dcfba4662b2299acb8d049a1ef)
    
typedef size_t(CUDA_CB* [CUoccupancyB2DSize](#group__CUDA__TYPES_1g6cb31f1273726f5567051e3e21607a45) )( int  blockSize ) 
    
typedef CUstream_st * [CUstream](#group__CUDA__TYPES_1gb946c7f02e09efd788a204718015d88a)
    
typedef void(CUDA_CB* [CUstreamCallback](#group__CUDA__TYPES_1ge5743a8c48527f1040107a68205c5ba9) )( CUstream hStream,  CUresult status, void*  userData ) 
    
typedef [CUsurfObject_v1](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g6cce9264e6b40e5c019c54077b2d46af) [CUsurfObject](#group__CUDA__TYPES_1g4acc685a8412637d05668e30e984e220)
    
typedef unsigned long long [CUsurfObject_v1](#group__CUDA__TYPES_1g6cce9264e6b40e5c019c54077b2d46af)
    
typedef CUsurfref_st * [CUsurfref](#group__CUDA__TYPES_1g7b99472b414f10b2c04dd2530dc7ea76)
    
typedef [CUtexObject_v1](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ga815719584f203b89c497bc2e783c483) [CUtexObject](#group__CUDA__TYPES_1g65fb6720dea73d56db0b4d4974be052d)
    
typedef unsigned long long [CUtexObject_v1](#group__CUDA__TYPES_1ga815719584f203b89c497bc2e783c483)
    
typedef CUtexref_st * [CUtexref](#group__CUDA__TYPES_1gec1e8eb9dc48ad748765d1fcc020d6b5)
    
typedef CUuserObject_st * [CUuserObject](#group__CUDA__TYPES_1g2578b65c87dc98d336f99edca913e92b)
    

### Enumerations

enum [CUDA_POINTER_ATTRIBUTE_ACCESS_FLAGS](#group__CUDA__TYPES_1g74f899b4840d900fcfbee6a417ad8cc6)
    
enum [CUGPUDirectRDMAWritesOrdering](#group__CUDA__TYPES_1g8d647023012ffc318ce86814fec05376)
    
enum [CUaccessProperty](#group__CUDA__TYPES_1gbf4806140e86865b45fc144941a6ced5)
    
enum [CUaddress_mode](#group__CUDA__TYPES_1gc925457ee7128d6251071f6ff7608887)
    
enum [CUarraySparseSubresourceType](#group__CUDA__TYPES_1gb7f440dccee1200001e4b14f53785d0a)
    
enum [CUarray_cubemap_face](#group__CUDA__TYPES_1g012fda14b50e7db8798a340627c4c330)
    
enum [CUarray_format](#group__CUDA__TYPES_1g9b009d9a6aa4c5765c8a00289b6068f9)
    
enum [CUasyncNotificationType](#group__CUDA__TYPES_1gc53959736ce07af4dbe840a5fd54bfff)
    
enum [CUatomicOperation](#group__CUDA__TYPES_1gfd7012de0abfe50cee089f3f00d6dcf3)
    
enum [CUatomicOperationCapability](#group__CUDA__TYPES_1gf8fbc0f84fd6461c5611b3935b26e22c)
    
enum [CUclusterSchedulingPolicy](#group__CUDA__TYPES_1g2d60fcf51c7e8a70bd27687f19543192)
    
enum [CUcomputemode](#group__CUDA__TYPES_1g637aab2eadb52e1c1c048b8bad9592d1)
    
enum [CUctx_flags](#group__CUDA__TYPES_1g9f889e28a45a295b5c8ce13aa05f6cd4)
    
enum [CUdeviceNumaConfig](#group__CUDA__TYPES_1gbd735e21702c410355167e04d3362eab)
    
enum [CUdevice_P2PAttribute](#group__CUDA__TYPES_1g578d7cf687ce20f7e99468e8c14e22de)
    
enum [CUdevice_attribute](#group__CUDA__TYPES_1ge12b8a782bebe21b1ac0091bf9f4e2a3)
    
enum [CUdriverProcAddressQueryResult](#group__CUDA__TYPES_1g4186e73ff4899ff0f2e750a09c5a9fb1)
    
enum [CUdriverProcAddress_flags](#group__CUDA__TYPES_1gf240acf5ce809c0bbbdfb73916c635bc)
    
enum [CUeglColorFormat](#group__CUDA__TYPES_1g38337000e43e400e77ad36c7e197a9f2)
    
enum [CUeglFrameType](#group__CUDA__TYPES_1gec3f4a4e1a5785b1aa0fcc209cd47c38)
    
enum [CUeglResourceLocationFlags](#group__CUDA__TYPES_1gf2804cd7cda3b8716c31ba620f644cd3)
    
enum [CUevent_flags](#group__CUDA__TYPES_1g5ae04079c671c8e659a3a27c7b23f629)
    
enum [CUevent_record_flags](#group__CUDA__TYPES_1g223a74c96434bb4e1d01c8685cbdef22)
    
enum [CUevent_sched_flags](#group__CUDA__TYPES_1gc767407706ebdb70e2e182eb87e45111)
    
enum [CUevent_wait_flags](#group__CUDA__TYPES_1g0dbe4cec219cab20846e3f269a5440d4)
    
enum [CUexecAffinityType](#group__CUDA__TYPES_1g14e6345acf2bda65be91eda77cf03f5c)
    
enum [CUexternalMemoryHandleType](#group__CUDA__TYPES_1gbca0bdde9a33c47058b5c97f21e2edd8)
    
enum [CUexternalSemaphoreHandleType](#group__CUDA__TYPES_1gfecb27c44dbd154273d24d35896a2920)
    
enum [CUfilter_mode](#group__CUDA__TYPES_1g4fb799d90872f1d6cd074b4349f37c2a)
    
enum [CUflushGPUDirectRDMAWritesOptions](#group__CUDA__TYPES_1gf34334d1d6892847a5d05be7ca8db3c6)
    
enum [CUflushGPUDirectRDMAWritesScope](#group__CUDA__TYPES_1g9eafc4def87e0f6600f905e756ec99d1)
    
enum [CUflushGPUDirectRDMAWritesTarget](#group__CUDA__TYPES_1g01251451232c43bc5c7cb067ed2c28ef)
    
enum [CUfunc_cache](#group__CUDA__TYPES_1g3b9bbcf42528b889e9dbe9cfa2aea3ec)
    
enum [CUfunction_attribute](#group__CUDA__TYPES_1g9d955dde0904a9b43ca4d875ac1551bc)
    
enum [CUgraphChildGraphNodeOwnership](#group__CUDA__TYPES_1g120aa1e0e07e6a5c012651b873732fa8)
    
enum [CUgraphConditionalNodeType](#group__CUDA__TYPES_1g04ade961d0263336423eb216fbe514da)
    
enum [CUgraphDebugDot_flags](#group__CUDA__TYPES_1g5b105736b4941ce6977fcee64a8e719f)
    
enum [CUgraphDependencyType](#group__CUDA__TYPES_1g4ce440cd353e7761fbf7de1ec963c0b2)
    
enum [CUgraphExecUpdateResult](#group__CUDA__TYPES_1g8edc8969ff6ae00b7cd5d7292f812c3c)
    
enum [CUgraphInstantiateResult](#group__CUDA__TYPES_1g863484740f7d9f82c908d228f791cc56)
    
enum [CUgraphInstantiate_flags](#group__CUDA__TYPES_1g070bf5517d3a7915667c256eefce4956)
    
enum [CUgraphNodeType](#group__CUDA__TYPES_1g0731a28f826922120d783d8444e154dc)
    
enum [CUgraphicsMapResourceFlags](#group__CUDA__TYPES_1gc7b51d0dd848c61e45d916a15fed74d3)
    
enum [CUgraphicsRegisterFlags](#group__CUDA__TYPES_1gaa05d87d332515f0fc5faefe147c817d)
    
enum [CUipcMem_flags](#group__CUDA__TYPES_1g871d09eefd2aacd3b10fe4f5f23b1a32)
    
enum [CUjitInputType](#group__CUDA__TYPES_1gc78e5cb421c428676861189048888958)
    
enum [CUjit_cacheMode](#group__CUDA__TYPES_1gce011cfe2d6b1fb734da48a6cf48fd04)
    
enum [CUjit_fallback](#group__CUDA__TYPES_1g4a1a92ea65e18b06907b981848c282f2)
    
enum [CUjit_option](#group__CUDA__TYPES_1g5527fa8030d5cabedc781a04dbd1997d)
    
enum [CUjit_target](#group__CUDA__TYPES_1ge443308cb7ed1d52b85b487305779184)
    
enum [CUlaunchAttributeID](#group__CUDA__TYPES_1g6f6565b334be6bb3134868e10bbdd331)
    
enum [CUlaunchAttributePortableClusterMode](#group__CUDA__TYPES_1geb6323dd92d20fdf48e4cf68122e77a1)
    
enum [CUlaunchMemSyncDomain](#group__CUDA__TYPES_1g471f645fa24df354626fe8107358e05f)
    
enum [CUlibraryOption](#group__CUDA__TYPES_1g8a1cdb7004bb8a24f1342de9004add23)
    
enum [CUlimit](#group__CUDA__TYPES_1ge24c2d4214af24139020f1aecaf32665)
    
enum [CUmemAccess_flags](#group__CUDA__TYPES_1gfba87b8c4a8cd091554d8e2c3fc9b40a)
    
enum [CUmemAllocationCompType](#group__CUDA__TYPES_1gc29a7f9bb71a4e605e2db54c8821b860)
    
enum [CUmemAllocationGranularity_flags](#group__CUDA__TYPES_1g3a202e4d32ae296db1af7efe75ce365d)
    
enum [CUmemAllocationHandleType](#group__CUDA__TYPES_1g450a23153d86fce0afe30e25d63caef9)
    
enum [CUmemAllocationType](#group__CUDA__TYPES_1g7ed3482e0df8712d79a99bcb3bc4a95b)
    
enum [CUmemAttach_flags](#group__CUDA__TYPES_1g17c5d5f9b585aa2d6f121847d1a78f4c)
    
enum [CUmemHandleType](#group__CUDA__TYPES_1g31a65081da1729d11a1d6f5a433d93b0)
    
enum [CUmemLocationType](#group__CUDA__TYPES_1g75cfd5b9fa5c1c6ee2be2547bfbe882e)
    
enum [CUmemOperationType](#group__CUDA__TYPES_1ge7469bd2e035fc9c937e84490fdcd349)
    
enum [CUmemPool_attribute](#group__CUDA__TYPES_1g5af6ea9ddd7633be98cb7de1bbf1d9f0)
    
enum [CUmemRangeFlags](#group__CUDA__TYPES_1g75c53565b19e5c434edc5a65a6a7ab20)
    
enum [CUmemRangeHandleType](#group__CUDA__TYPES_1g579b315f05d1e65a4f3de7da45013210)
    
enum [CUmem_advise](#group__CUDA__TYPES_1gcfe2ed2d4567745dd4ad41034136fff3)
    
enum [CUmemcpy3DOperandType](#group__CUDA__TYPES_1g507c7c67580a9b998fd8a59ce883c7d4)
    
enum [CUmemcpyFlags](#group__CUDA__TYPES_1g0badb1f4f792793fdcf4a78593b4655a)
    
enum [CUmemcpySrcAccessOrder](#group__CUDA__TYPES_1g88fcbe39c3714884fcd1ca9d3b9e4251)
    
enum [CUmemorytype](#group__CUDA__TYPES_1g8a114cc994ad2e865c44ef3838eaec72)
    
enum [CUmulticastGranularity_flags](#group__CUDA__TYPES_1gcdeff171670a788001418262a0f88378)
    
enum [CUoccupancy_flags](#group__CUDA__TYPES_1g40caa223198d058e073116b6a55eb895)
    
enum [CUpointer_attribute](#group__CUDA__TYPES_1gc2cce590e35080745e72633dfc6e0b60)
    
enum [CUprocessState](#group__CUDA__TYPES_1gc96cdda177a2b8c296144567cbea4f23)
    
enum [CUresourceViewFormat](#group__CUDA__TYPES_1ge7db5e5fe7c197287e55f2e97289dfcf)
    
enum [CUresourcetype](#group__CUDA__TYPES_1g9f0a76c9f6be437e75c8310aea5280f6)
    
enum [CUresult](#group__CUDA__TYPES_1gc6c391505e117393cc2558fff6bfc2e9)
    
enum [CUsharedMemoryMode](#group__CUDA__TYPES_1g8cf00a04fc5ec661a87312d5c0364bac)
    
enum [CUshared_carveout](#group__CUDA__TYPES_1g123b546391ea75a75bf284305f300dd6)
    
enum [CUsharedconfig](#group__CUDA__TYPES_1g92d66e95f602cb9fdaf0682c260c241b)
    
enum [CUstreamAtomicReductionDataType](#group__CUDA__TYPES_1g6696baa3803f509177b56cde1f69d1eb)
    
enum [CUstreamAtomicReductionOpType](#group__CUDA__TYPES_1gc47490b10664acc736e08943531a4592)
    
enum [CUstreamBatchMemOpType](#group__CUDA__TYPES_1gb257b534afdb704b6ebdb99c16a5b292)
    
enum [CUstreamCaptureMode](#group__CUDA__TYPES_1gd984ba65031d63f1ed11ec76728c2669)
    
enum [CUstreamCaptureStatus](#group__CUDA__TYPES_1g7480c0f2bd19894e54fcd2c04d6efb91)
    
enum [CUstreamMemoryBarrier_flags](#group__CUDA__TYPES_1gd21e1cc26a66b2451b81bdc9ff88610d)
    
enum [CUstreamUpdateCaptureDependencies_flags](#group__CUDA__TYPES_1gef58550e3d1f6d73c7e326455e744663)
    
enum [CUstreamWaitValue_flags](#group__CUDA__TYPES_1gf16864e8693d888f8178067470001b21)
    
enum [CUstreamWriteValue_flags](#group__CUDA__TYPES_1g57787c039734758648d92109c7373141)
    
enum [CUstream_flags](#group__CUDA__TYPES_1g775cb4ffbb7adf91e190067d9ad1752a)
    
enum [CUtensorMapDataType](#group__CUDA__TYPES_1g42bfc19a0751d7183ee94faf9d9e779d)
    
enum [CUtensorMapFloatOOBfill](#group__CUDA__TYPES_1gde9161158bee466f4f92be353c52480e)
    
enum [CUtensorMapIm2ColWideMode](#group__CUDA__TYPES_1g13a0a2e4907f0ec36e8180230644651b)
    
enum [CUtensorMapInterleave](#group__CUDA__TYPES_1g4af9a09e04bb8fc817eeb7be1c5cea70)
    
enum [CUtensorMapL2promotion](#group__CUDA__TYPES_1ga054bf4ec364bd7bd00966a03cf51fb7)
    
enum [CUtensorMapSwizzle](#group__CUDA__TYPES_1g0bc04417bd8ce2c64d204bc3cbc25b58)
    
enum [CUuserObjectRetain_flags](#group__CUDA__TYPES_1g1649c3055c83c32f812faac63c8da0b1)
    
enum [CUuserObject_flags](#group__CUDA__TYPES_1g11c53cd19ee840b3b0f597d57451e943)
    
enum [cl_context_flags](#group__CUDA__TYPES_1g177539f817e4453fa47e60b431d82ddb)
    
enum [cl_event_flags](#group__CUDA__TYPES_1ged3b1af3c026dd8b2788f81a45ab0fe0)
    

### Defines

#define CUDA_ARRAY3D_2DARRAY 0x01
    

Deprecated, use CUDA_ARRAY3D_LAYERED 

#define CUDA_ARRAY3D_COLOR_ATTACHMENT 0x20
    

This flag indicates that the CUDA array may be bound as a color target in an external graphics API 

#define CUDA_ARRAY3D_CUBEMAP 0x04
    

If set, the CUDA array is a collection of six 2D arrays, representing faces of a cube. The width of such a CUDA array must be equal to its height, and Depth must be six. If [CUDA_ARRAY3D_LAYERED](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ge4adf555c51852623a3dea962ab8ee85) flag is also set, then the CUDA array is a collection of cubemaps and Depth must be a multiple of six. 

#define CUDA_ARRAY3D_DEFERRED_MAPPING 0x80
    

This flag if set indicates that the CUDA array or CUDA mipmapped array will allow deferred memory mapping 

#define CUDA_ARRAY3D_DEPTH_TEXTURE 0x10
    

This flag if set indicates that the CUDA array is a DEPTH_TEXTURE. 

#define CUDA_ARRAY3D_LAYERED 0x01
    

If set, the CUDA array is a collection of layers, where each layer is either a 1D or a 2D array and the Depth member of CUDA_ARRAY3D_DESCRIPTOR specifies the number of layers, not the depth of a 3D array. 

#define CUDA_ARRAY3D_SPARSE 0x40
    

This flag if set indicates that the CUDA array or CUDA mipmapped array is a sparse CUDA array or CUDA mipmapped array respectively 

#define CUDA_ARRAY3D_SURFACE_LDST 0x02
    

This flag must be set in order to bind a surface reference to the CUDA array 

#define CUDA_ARRAY3D_TEXTURE_GATHER 0x08
    

This flag must be set in order to perform texture gather operations on a CUDA array. 

#define CUDA_ARRAY3D_VIDEO_ENCODE_DECODE 0x100
    

This flag indicates that the CUDA array will be used for hardware accelerated video encode/decode operations. 

#define CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_POST_LAUNCH_SYNC 0x02
    

If set, any subsequent work pushed in a stream that participated in a call to [cuLaunchCooperativeKernelMultiDevice](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC__DEPRECATED.html#group__CUDA__EXEC__DEPRECATED_1g1d34025bc4f8fcec82fbcfc18d07a6e2 "Launches CUDA functions on multiple devices where thread blocks can cooperate and synchronize as they execute.") will only wait for the kernel launched on the GPU corresponding to that stream to complete before it begins execution. 

#define CUDA_COOPERATIVE_LAUNCH_MULTI_DEVICE_NO_PRE_LAUNCH_SYNC 0x01
    

If set, each kernel launched as part of [cuLaunchCooperativeKernelMultiDevice](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC__DEPRECATED.html#group__CUDA__EXEC__DEPRECATED_1g1d34025bc4f8fcec82fbcfc18d07a6e2 "Launches CUDA functions on multiple devices where thread blocks can cooperate and synchronize as they execute.") only waits for prior work in the stream corresponding to that GPU to complete before the kernel begins execution. 

#define CUDA_EGL_INFINITE_TIMEOUT 0xFFFFFFFF
    

Indicates that timeout for [cuEGLStreamConsumerAcquireFrame](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EGL.html#group__CUDA__EGL_1g10507a0acb74a90136caacb363a3c6a7 "Acquire an image frame from the EGLStream with CUDA as a consumer.") is infinite. 

#define CUDA_EXTERNAL_MEMORY_DEDICATED 0x1
    

Indicates that the external memory object is a dedicated resource 

#define CUDA_EXTERNAL_SEMAPHORE_SIGNAL_SKIP_NVSCIBUF_MEMSYNC 0x01
    

When the `flags` parameter of CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS contains this flag, it indicates that signaling an external semaphore object should skip performing appropriate memory synchronization operations over all the external memory objects that are imported as [CU_EXTERNAL_MEMORY_HANDLE_TYPE_NVSCIBUF](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggbca0bdde9a33c47058b5c97f21e2edd8adf93206205d155aed8228f4a118d6ee), which otherwise are performed by default to ensure data coherency with other importers of the same NvSciBuf memory objects. 

#define CUDA_EXTERNAL_SEMAPHORE_WAIT_SKIP_NVSCIBUF_MEMSYNC 0x02
    

When the `flags` parameter of CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS contains this flag, it indicates that waiting on an external semaphore object should skip performing appropriate memory synchronization operations over all the external memory objects that are imported as [CU_EXTERNAL_MEMORY_HANDLE_TYPE_NVSCIBUF](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggbca0bdde9a33c47058b5c97f21e2edd8adf93206205d155aed8228f4a118d6ee), which otherwise are performed by default to ensure data coherency with other importers of the same NvSciBuf memory objects. 

#define CUDA_NVSCISYNC_ATTR_SIGNAL 0x1
    

When `flags` of [cuDeviceGetNvSciSyncAttributes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g0991e2b2b3cedee1ca77d6376e581335 "Return NvSciSync attributes that this device can support.") is set to this, it indicates that application needs signaler specific NvSciSyncAttr to be filled by [cuDeviceGetNvSciSyncAttributes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g0991e2b2b3cedee1ca77d6376e581335 "Return NvSciSync attributes that this device can support."). 

#define CUDA_NVSCISYNC_ATTR_WAIT 0x2
    

When `flags` of [cuDeviceGetNvSciSyncAttributes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g0991e2b2b3cedee1ca77d6376e581335 "Return NvSciSync attributes that this device can support.") is set to this, it indicates that application needs waiter specific NvSciSyncAttr to be filled by [cuDeviceGetNvSciSyncAttributes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g0991e2b2b3cedee1ca77d6376e581335 "Return NvSciSync attributes that this device can support."). 

#define CUDA_VERSION 13030
    

CUDA API version number 

#define CU_ARRAY_SPARSE_PROPERTIES_SINGLE_MIPTAIL 0x1
    

Indicates that the layered sparse CUDA array or CUDA mipmapped array has a single mip tail region for all layers 

#define CU_DEVICE_CPU ((CUdevice)-1)
    

Device that represents the CPU 

#define CU_DEVICE_INVALID ((CUdevice)-2)
    

Device that represents an invalid device 

#define CU_GRAPH_COND_ASSIGN_DEFAULT 0x1
    

Conditional node handle flags Default value is applied when graph is launched. 

#define CU_GRAPH_KERNEL_NODE_PORT_DEFAULT 0
    

This port activates when the kernel has finished executing. 

#define CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER 2
    

This port activates when all blocks of the kernel have begun execution. See also [CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg6f6565b334be6bb3134868e10bbdd33121248c3419121151076d819052270513). 

#define CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC 1
    

This port activates when all blocks of the kernel have performed [cudaTriggerProgrammaticLaunchCompletion()](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html#group__CUDART__EXECUTION_1ge194af462d927583bed3acf60d450218) or have terminated. It must be used with edge type [CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg4ce440cd353e7761fbf7de1ec963c0b2aa68c8a335b9f623a1004bfc98cf0e2b). See also [CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg6f6565b334be6bb3134868e10bbdd3311667102e857f5d37bb4f460c530dfb13). 

#define CU_IPC_HANDLE_SIZE 64
    

CUDA IPC handle size 

#define CU_LAUNCH_KERNEL_REQUIRED_BLOCK_DIM 1
    

Launch with the required block dimension. 

#define CU_LAUNCH_PARAM_BUFFER_POINTER 
    

Indicator that the next value in the `extra` parameter to [cuLaunchKernel](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1gb8f3dc3031b40da29d5f9a7139e52e15 "Launches a CUDA function CUfunction or a CUDA kernel CUkernel.") will be a pointer to a buffer containing all kernel parameters used for launching kernel `f`. This buffer needs to honor all alignment/padding requirements of the individual parameters. If [CU_LAUNCH_PARAM_BUFFER_SIZE](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gf339c057cd94562ead93a192e11c17e9) is not also specified in the `extra` array, then [CU_LAUNCH_PARAM_BUFFER_POINTER](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g36d10d0b40c51372877578a2cffd6acd) will have no effect. 

######  Value 

((void*)CU_LAUNCH_PARAM_BUFFER_POINTER_AS_INT)

#define CU_LAUNCH_PARAM_BUFFER_POINTER_AS_INT 0x01
    

C++ compile time constant for CU_LAUNCH_PARAM_BUFFER_POINTER 

#define CU_LAUNCH_PARAM_BUFFER_SIZE 
    

Indicator that the next value in the `extra` parameter to [cuLaunchKernel](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1gb8f3dc3031b40da29d5f9a7139e52e15 "Launches a CUDA function CUfunction or a CUDA kernel CUkernel.") will be a pointer to a size_t which contains the size of the buffer specified with [CU_LAUNCH_PARAM_BUFFER_POINTER](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g36d10d0b40c51372877578a2cffd6acd). It is required that [CU_LAUNCH_PARAM_BUFFER_POINTER](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g36d10d0b40c51372877578a2cffd6acd) also be specified in the `extra` array if the value associated with [CU_LAUNCH_PARAM_BUFFER_SIZE](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gf339c057cd94562ead93a192e11c17e9) is not zero. 

######  Value 

((void*)CU_LAUNCH_PARAM_BUFFER_SIZE_AS_INT)

#define CU_LAUNCH_PARAM_BUFFER_SIZE_AS_INT 0x02
    

C++ compile time constant for CU_LAUNCH_PARAM_BUFFER_SIZE 

#define CU_LAUNCH_PARAM_END 
    

End of array terminator for the `extra` parameter to [cuLaunchKernel](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1gb8f3dc3031b40da29d5f9a7139e52e15 "Launches a CUDA function CUfunction or a CUDA kernel CUkernel.")

######  Value 

((void*)CU_LAUNCH_PARAM_END_AS_INT)

#define CU_LAUNCH_PARAM_END_AS_INT 0x00
    

C++ compile time constant for CU_LAUNCH_PARAM_END 

#define CU_MEMHOSTALLOC_DEVICEMAP 0x02
    

If set, host memory is mapped into CUDA address space and [cuMemHostGetDevicePointer()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g57a39e5cba26af4d06be67fc77cc62f0 "Passes back device pointer of mapped pinned memory.") may be called on the host pointer. Flag for [cuMemHostAlloc()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g572ca4011bfcb25034888a14d4e035b9 "Allocates page-locked host memory.")

#define CU_MEMHOSTALLOC_PORTABLE 0x01
    

If set, host memory is portable between CUDA contexts. Flag for [cuMemHostAlloc()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g572ca4011bfcb25034888a14d4e035b9 "Allocates page-locked host memory.")

#define CU_MEMHOSTALLOC_WRITECOMBINED 0x04
    

If set, host memory is allocated as write-combined - fast to write, faster to DMA, slow to read except via SSE4 streaming load instruction (MOVNTDQA). Flag for [cuMemHostAlloc()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g572ca4011bfcb25034888a14d4e035b9 "Allocates page-locked host memory.")

#define CU_MEMHOSTREGISTER_DEVICEMAP 0x02
    

If set, host memory is mapped into CUDA address space and [cuMemHostGetDevicePointer()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g57a39e5cba26af4d06be67fc77cc62f0 "Passes back device pointer of mapped pinned memory.") may be called on the host pointer. Flag for [cuMemHostRegister()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1gf0a9fe11544326dabd743b7aa6b54223 "Registers an existing host memory range for use by CUDA.")

#define CU_MEMHOSTREGISTER_IOMEMORY 0x04
    

If set, the passed memory pointer is treated as pointing to some memory-mapped I/O space, e.g. belonging to a third-party PCIe device. On Windows the flag is a no-op. On Linux that memory is marked as non cache-coherent for the GPU and is expected to be physically contiguous. It may return [CUDA_ERROR_NOT_PERMITTED](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggc6c391505e117393cc2558fff6bfc2e9e23d0197c490ec332a43e55b167968a3) if run as an unprivileged user, [CUDA_ERROR_NOT_SUPPORTED](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggc6c391505e117393cc2558fff6bfc2e954756ae7ade0dfd09faeccb513dd831b) on older Linux kernel versions. On all other platforms, it is not supported and [CUDA_ERROR_NOT_SUPPORTED](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggc6c391505e117393cc2558fff6bfc2e954756ae7ade0dfd09faeccb513dd831b) is returned. Flag for [cuMemHostRegister()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1gf0a9fe11544326dabd743b7aa6b54223 "Registers an existing host memory range for use by CUDA.")

#define CU_MEMHOSTREGISTER_PORTABLE 0x01
    

If set, host memory is portable between CUDA contexts. Flag for [cuMemHostRegister()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1gf0a9fe11544326dabd743b7aa6b54223 "Registers an existing host memory range for use by CUDA.")

#define CU_MEMHOSTREGISTER_READ_ONLY 0x08
    

If set, the passed memory pointer is treated as pointing to memory that is considered read-only by the device. On platforms without [CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a352c58d6fd1d3a72673cce199ab30cd40), this flag is required in order to register memory mapped to the CPU as read-only. Support for the use of this flag can be queried from the device attribute [CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a33a3a9091a7991536d507dd5eff146d2b). Using this flag with a current context associated with a device that does not have this attribute set will cause [cuMemHostRegister](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1gf0a9fe11544326dabd743b7aa6b54223 "Registers an existing host memory range for use by CUDA.") to error with [CUDA_ERROR_NOT_SUPPORTED](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggc6c391505e117393cc2558fff6bfc2e954756ae7ade0dfd09faeccb513dd831b). 

#define CU_MEM_CREATE_USAGE_HW_DECOMPRESS 0x2
    

This flag, if set, indicates that the memory will be used as a buffer for hardware accelerated decompression. 

#define CU_MEM_CREATE_USAGE_TILE_POOL 0x1
    

This flag if set indicates that the memory will be used as a tile pool. 

#define CU_MEM_POOL_CREATE_USAGE_HW_DECOMPRESS 0x2
    

This flag, if set, indicates that the memory will be used as a buffer for hardware accelerated decompression. 

#define CU_PARAM_TR_DEFAULT -1
    

For texture references loaded into the module, use default texunit from texture reference. 

#define CU_STREAM_LEGACY ((CUstream)0x1)
    

Legacy stream handle

Stream handle that can be passed as a CUstream to use an implicit stream with legacy synchronization behavior.

See details of the [synchronization behavior](https://docs.nvidia.com/cuda/cuda-driver-api/stream-sync-behavior.html#stream-sync-behavior). 

#define CU_STREAM_PER_THREAD ((CUstream)0x2)
    

Per-thread stream handle

Stream handle that can be passed as a CUstream to use an implicit stream with per-thread synchronization behavior.

See details of the [synchronization behavior](https://docs.nvidia.com/cuda/cuda-driver-api/stream-sync-behavior.html#stream-sync-behavior). 

#define CU_TENSOR_MAP_NUM_QWORDS 16
    

Size of tensor map descriptor 

#define CU_TRSA_OVERRIDE_FORMAT 0x01
    

Override the texref format with a format inferred from the array. Flag for [cuTexRefSetArray()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXREF__DEPRECATED.html#group__CUDA__TEXREF__DEPRECATED_1gac3a34b4b10983433865fdadb83b9118 "Binds an array as a texture reference.")

#define CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION 0x20
    

Disable any trilinear filtering optimizations. Flag for [cuTexRefSetFlags()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXREF__DEPRECATED.html#group__CUDA__TEXREF__DEPRECATED_1g9d4816a6561e1d09e0eef9f9c0cdbfa2 "Sets the flags for a texture reference.") and [cuTexObjectCreate()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXOBJECT.html#group__CUDA__TEXOBJECT_1g1f6dd0f9cbf56db725b1f45aa0a7218a "Creates a texture object.")

#define CU_TRSF_NORMALIZED_COORDINATES 0x02
    

Use normalized texture coordinates in the range [0,1) instead of [0,dim). Flag for [cuTexRefSetFlags()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXREF__DEPRECATED.html#group__CUDA__TEXREF__DEPRECATED_1g9d4816a6561e1d09e0eef9f9c0cdbfa2 "Sets the flags for a texture reference.") and [cuTexObjectCreate()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXOBJECT.html#group__CUDA__TEXOBJECT_1g1f6dd0f9cbf56db725b1f45aa0a7218a "Creates a texture object.")

#define CU_TRSF_READ_AS_INTEGER 0x01
    

Read the texture as integers rather than promoting the values to floats in the range [0,1]. Flag for [cuTexRefSetFlags()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXREF__DEPRECATED.html#group__CUDA__TEXREF__DEPRECATED_1g9d4816a6561e1d09e0eef9f9c0cdbfa2 "Sets the flags for a texture reference.") and [cuTexObjectCreate()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXOBJECT.html#group__CUDA__TEXOBJECT_1g1f6dd0f9cbf56db725b1f45aa0a7218a "Creates a texture object.")

#define CU_TRSF_SEAMLESS_CUBEMAP 0x40
    

Enable seamless cube map filtering. Flag for [cuTexObjectCreate()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXOBJECT.html#group__CUDA__TEXOBJECT_1g1f6dd0f9cbf56db725b1f45aa0a7218a "Creates a texture object.")

#define CU_TRSF_SRGB 0x10
    

Perform sRGB->linear conversion during texture read. Flag for [cuTexRefSetFlags()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXREF__DEPRECATED.html#group__CUDA__TEXREF__DEPRECATED_1g9d4816a6561e1d09e0eef9f9c0cdbfa2 "Sets the flags for a texture reference.") and [cuTexObjectCreate()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TEXOBJECT.html#group__CUDA__TEXOBJECT_1g1f6dd0f9cbf56db725b1f45aa0a7218a "Creates a texture object.")

#define MAX_PLANES 3
    

Maximum number of planes per frame 

### Typedefs

typedef struct [CUaccessPolicyWindow_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUaccessPolicyWindow__v1.html#structCUaccessPolicyWindow__v1) CUaccessPolicyWindow
    

Access policy window 

typedef CUarray_st * CUarray
    

CUDA array 

void ( *CUasyncCallback )( CUasyncNotificationInfo*  info, void*  userData,  CUasyncCallbackHandle callback ) 
    

CUDA async notification callback 

######  Parameters 

`info`
    Information describing what actions to take as a result of this notification. 
`userData`
    Pointer to user defined data provided at callback registration. 
`CUasyncCallbackHandle callback`
    

typedef CUasyncCallbackEntry_st * CUasyncCallbackHandle
    

CUDA async notification callback handle 

typedef CUctx_st * CUcontext
    

A regular context handle 

typedef [CUdevice_v1](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g076bf10c9854909b235da7681f3d7ae7) CUdevice
    

CUDA device 

typedef int CUdevice_v1
    

CUDA device 

typedef [CUdeviceptr_v2](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gb9e6607b17e7861edc427e4a7070bc3d) CUdeviceptr
    

CUDA device pointer 

typedef unsigned int CUdeviceptr_v2
    

CUDA device pointer CUdeviceptr is defined as an unsigned integer type whose size matches the size of a pointer on the target platform. 

typedef CUeglStreamConnection_st * CUeglStreamConnection
    

CUDA EGLSream Connection 

typedef CUevent_st * CUevent
    

CUDA event 

typedef struct [CUexecAffinityParam_v1](https://docs.nvidia.com/cuda/cuda-driver-api/structCUexecAffinityParam__v1.html#structCUexecAffinityParam__v1) CUexecAffinityParam
    

Execution Affinity Parameters 

typedef CUextMemory_st * CUexternalMemory
    

CUDA external memory 

typedef CUextSemaphore_st * CUexternalSemaphore
    

CUDA external semaphore 

typedef CUfunc_st * CUfunction
    

CUDA function 

typedef CUgraph_st * CUgraph
    

CUDA graph 

typedef cuuint64_t CUgraphConditionalHandle
    

CUDA graph conditional handle 

typedef CUgraphDeviceUpdatableNode_st * CUgraphDeviceNode
    

CUDA graph device node handle 

typedef CUgraphExec_st * CUgraphExec
    

CUDA executable graph 

typedef CUgraphNode_st * CUgraphNode
    

CUDA graph node 

typedef CUgraphicsResource_st * CUgraphicsResource
    

CUDA graphics interop resource 

typedef CUgreenCtx_st * CUgreenCtx
    

A green context handle. This handle can be used safely from only one CPU thread at a time. Created via [cuGreenCtxCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html#group__CUDA__GREEN__CONTEXTS_1ga6da4f9959fd48d1f1a5cbedbec54e65 "Creates a green context with a specified set of resources.")

void(CUDA_CB* CUhostFn )( void*  userData ) 
    

CUDA host function 

######  Parameters 

`userData`
    Argument value passed to the function 

typedef CUkern_st * CUkernel
    

CUDA kernel 

typedef CUlib_st * CUlibrary
    

CUDA library 

typedef CUmemPoolHandle_st * CUmemoryPool
    

CUDA memory pool 

typedef CUmipmappedArray_st * CUmipmappedArray
    

CUDA mipmapped array 

typedef CUmod_st * CUmodule
    

CUDA module 

size_t(CUDA_CB* CUoccupancyB2DSize )( int  blockSize ) 
    

Block size to per-block dynamic shared memory mapping for a certain kernel 

######  Parameters 

`blockSize`
    Block size of the kernel.

###### Returns

The dynamic shared memory needed by a block. 

typedef CUstream_st * CUstream
    

CUDA stream 

void(CUDA_CB* CUstreamCallback )( CUstream hStream,  CUresult status, void*  userData ) 
    

CUDA stream callback 

######  Parameters 

`hStream`
    The stream the callback was added to, as passed to [cuStreamAddCallback](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g613d97a277d7640f4cb1c03bd51c2483 "Add a callback to a compute stream."). May be NULL. 
`CUresult status`
    
`userData`
    User parameter provided at registration. 

typedef [CUsurfObject_v1](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g6cce9264e6b40e5c019c54077b2d46af) CUsurfObject
    

An opaque value that represents a CUDA surface object 

typedef unsigned long long CUsurfObject_v1
    

An opaque value that represents a CUDA surface object 

typedef CUsurfref_st * CUsurfref
    

CUDA surface reference 

typedef [CUtexObject_v1](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ga815719584f203b89c497bc2e783c483) CUtexObject
    

An opaque value that represents a CUDA texture object 

typedef unsigned long long CUtexObject_v1
    

An opaque value that represents a CUDA texture object 

typedef CUtexref_st * CUtexref
    

CUDA texture reference 

typedef CUuserObject_st * CUuserObject
    

CUDA user object for graphs 

### Enumerations

enum CUDA_POINTER_ATTRIBUTE_ACCESS_FLAGS
    

Access flags that specify the level of access the current context's device has on the memory referenced. 

######  Values 

CU_POINTER_ATTRIBUTE_ACCESS_FLAG_NONE = 0x0
    No access, meaning the device cannot access this memory at all, thus must be staged through accessible memory in order to complete certain operations 
CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READ = 0x1
    Read-only access, meaning writes to this memory are considered invalid accesses and thus return error in that case. 
CU_POINTER_ATTRIBUTE_ACCESS_FLAG_READWRITE = 0x3
    Read-write access, the device has full read-write access to the memory 

enum CUGPUDirectRDMAWritesOrdering
    

Platform native ordering for GPUDirect RDMA writes 

######  Values 

CU_GPU_DIRECT_RDMA_WRITES_ORDERING_NONE = 0
    The device does not natively support ordering of remote writes. [cuFlushGPUDirectRDMAWrites()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g265e3c82ef0f0fe035f85c4c45a8fbdf "Blocks until remote writes are visible to the specified scope.") can be leveraged if supported. 
CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER = 100
    Natively, the device can consistently consume remote writes, although other CUDA devices may not. 
CU_GPU_DIRECT_RDMA_WRITES_ORDERING_ALL_DEVICES = 200
    Any CUDA device in the system can consistently consume remote writes to this device. 

enum CUaccessProperty
    

Specifies performance hint with [CUaccessPolicyWindow](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g1838e6438f39944217e384bf2adad477) for hitProp and missProp members. 

######  Values 

CU_ACCESS_PROPERTY_NORMAL = 0
    Normal cache persistence. 
CU_ACCESS_PROPERTY_STREAMING = 1
    Streaming access is less likely to persit from cache. 
CU_ACCESS_PROPERTY_PERSISTING = 2
    Persisting access is more likely to persist in cache. 

enum CUaddress_mode
    

Texture reference addressing modes 

######  Values 

CU_TR_ADDRESS_MODE_WRAP = 0
    Wrapping address mode 
CU_TR_ADDRESS_MODE_CLAMP = 1
    Clamp to edge address mode 
CU_TR_ADDRESS_MODE_MIRROR = 2
    Mirror address mode 
CU_TR_ADDRESS_MODE_BORDER = 3
    Border address mode 

enum CUarraySparseSubresourceType
    

Sparse subresource types 

######  Values 

CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL = 0
    
CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL = 1
    

enum CUarray_cubemap_face
    

Array indices for cube faces 

######  Values 

CU_CUBEMAP_FACE_POSITIVE_X = 0x00
    Positive X face of cubemap 
CU_CUBEMAP_FACE_NEGATIVE_X = 0x01
    Negative X face of cubemap 
CU_CUBEMAP_FACE_POSITIVE_Y = 0x02
    Positive Y face of cubemap 
CU_CUBEMAP_FACE_NEGATIVE_Y = 0x03
    Negative Y face of cubemap 
CU_CUBEMAP_FACE_POSITIVE_Z = 0x04
    Positive Z face of cubemap 
CU_CUBEMAP_FACE_NEGATIVE_Z = 0x05
    Negative Z face of cubemap 

enum CUarray_format
    

Array formats 

######  Values 

CU_AD_FORMAT_UNSIGNED_INT8 = 0x01
    Unsigned 8-bit integers 
CU_AD_FORMAT_UNSIGNED_INT16 = 0x02
    Unsigned 16-bit integers 
CU_AD_FORMAT_UNSIGNED_INT32 = 0x03
    Unsigned 32-bit integers 
CU_AD_FORMAT_SIGNED_INT8 = 0x08
    Signed 8-bit integers 
CU_AD_FORMAT_SIGNED_INT16 = 0x09
    Signed 16-bit integers 
CU_AD_FORMAT_SIGNED_INT32 = 0x0a
    Signed 32-bit integers 
CU_AD_FORMAT_HALF = 0x10
    16-bit floating point 
CU_AD_FORMAT_FLOAT = 0x20
    32-bit floating point 
CU_AD_FORMAT_NV12 = 0xb0
    8-bit YUV planar format, with 4:2:0 sampling 
CU_AD_FORMAT_UNORM_INT8X1 = 0xc0
    1 channel unsigned 8-bit normalized integer 
CU_AD_FORMAT_UNORM_INT8X2 = 0xc1
    2 channel unsigned 8-bit normalized integer 
CU_AD_FORMAT_UNORM_INT8X4 = 0xc2
    4 channel unsigned 8-bit normalized integer 
CU_AD_FORMAT_UNORM_INT16X1 = 0xc3
    1 channel unsigned 16-bit normalized integer 
CU_AD_FORMAT_UNORM_INT16X2 = 0xc4
    2 channel unsigned 16-bit normalized integer 
CU_AD_FORMAT_UNORM_INT16X4 = 0xc5
    4 channel unsigned 16-bit normalized integer 
CU_AD_FORMAT_SNORM_INT8X1 = 0xc6
    1 channel signed 8-bit normalized integer 
CU_AD_FORMAT_SNORM_INT8X2 = 0xc7
    2 channel signed 8-bit normalized integer 
CU_AD_FORMAT_SNORM_INT8X4 = 0xc8
    4 channel signed 8-bit normalized integer 
CU_AD_FORMAT_SNORM_INT16X1 = 0xc9
    1 channel signed 16-bit normalized integer 
CU_AD_FORMAT_SNORM_INT16X2 = 0xca
    2 channel signed 16-bit normalized integer 
CU_AD_FORMAT_SNORM_INT16X4 = 0xcb
    4 channel signed 16-bit normalized integer 
CU_AD_FORMAT_BC1_UNORM = 0x91
    4 channel unsigned normalized block-compressed (BC1 compression) format 
CU_AD_FORMAT_BC1_UNORM_SRGB = 0x92
    4 channel unsigned normalized block-compressed (BC1 compression) format with sRGB encoding 
CU_AD_FORMAT_BC2_UNORM = 0x93
    4 channel unsigned normalized block-compressed (BC2 compression) format 
CU_AD_FORMAT_BC2_UNORM_SRGB = 0x94
    4 channel unsigned normalized block-compressed (BC2 compression) format with sRGB encoding 
CU_AD_FORMAT_BC3_UNORM = 0x95
    4 channel unsigned normalized block-compressed (BC3 compression) format 
CU_AD_FORMAT_BC3_UNORM_SRGB = 0x96
    4 channel unsigned normalized block-compressed (BC3 compression) format with sRGB encoding 
CU_AD_FORMAT_BC4_UNORM = 0x97
    1 channel unsigned normalized block-compressed (BC4 compression) format 
CU_AD_FORMAT_BC4_SNORM = 0x98
    1 channel signed normalized block-compressed (BC4 compression) format 
CU_AD_FORMAT_BC5_UNORM = 0x99
    2 channel unsigned normalized block-compressed (BC5 compression) format 
CU_AD_FORMAT_BC5_SNORM = 0x9a
    2 channel signed normalized block-compressed (BC5 compression) format 
CU_AD_FORMAT_BC6H_UF16 = 0x9b
    3 channel unsigned half-float block-compressed (BC6H compression) format 
CU_AD_FORMAT_BC6H_SF16 = 0x9c
    3 channel signed half-float block-compressed (BC6H compression) format 
CU_AD_FORMAT_BC7_UNORM = 0x9d
    4 channel unsigned normalized block-compressed (BC7 compression) format 
CU_AD_FORMAT_BC7_UNORM_SRGB = 0x9e
    4 channel unsigned normalized block-compressed (BC7 compression) format with sRGB encoding 
CU_AD_FORMAT_P010 = 0x9f
    10-bit YUV planar format, with 4:2:0 sampling 
CU_AD_FORMAT_P016 = 0xa1
    16-bit YUV planar format, with 4:2:0 sampling 
CU_AD_FORMAT_NV16 = 0xa2
    8-bit YUV planar format, with 4:2:2 sampling 
CU_AD_FORMAT_P210 = 0xa3
    10-bit YUV planar format, with 4:2:2 sampling 
CU_AD_FORMAT_P216 = 0xa4
    16-bit YUV planar format, with 4:2:2 sampling 
CU_AD_FORMAT_YUY2 = 0xa5
    2 channel, 8-bit YUV packed planar format, with 4:2:2 sampling 
CU_AD_FORMAT_Y210 = 0xa6
    2 channel, 10-bit YUV packed planar format, with 4:2:2 sampling 
CU_AD_FORMAT_Y216 = 0xa7
    2 channel, 16-bit YUV packed planar format, with 4:2:2 sampling 
CU_AD_FORMAT_AYUV = 0xa8
    4 channel, 8-bit YUV packed planar format, with 4:4:4 sampling 
CU_AD_FORMAT_Y410 = 0xa9
    10-bit YUV packed planar format, with 4:4:4 sampling 
CU_AD_FORMAT_Y416 = 0xb1
    4 channel, 12-bit YUV packed planar format, with 4:4:4 sampling 
CU_AD_FORMAT_Y444_PLANAR8 = 0xb2
    3 channel 8-bit YUV planar format, with 4:4:4 sampling 
CU_AD_FORMAT_Y444_PLANAR10 = 0xb3
    3 channel 10-bit YUV planar format, with 4:4:4 sampling 
CU_AD_FORMAT_YUV444_8bit_SemiPlanar = 0xb4
    3 channel 8-bit YUV semi-planar format, with 4:4:4 sampling 
CU_AD_FORMAT_YUV444_16bit_SemiPlanar = 0xb5
    3 channel 16-bit YUV semi-planar format, with 4:4:4 sampling 
CU_AD_FORMAT_UNORM_INT_101010_2 = 0x50
    4 channel unorm R10G10B10A2 RGB format 
CU_AD_FORMAT_UINT8_PACKED_422 = 0x51
    4 channel unsigned 8-bit YUV packed format, with 4:2:2 sampling 
CU_AD_FORMAT_UINT8_PACKED_444 = 0x52
    4 channel unsigned 8-bit YUV packed format, with 4:4:4 sampling 
CU_AD_FORMAT_UINT8_SEMIPLANAR_420 = 0x53
    3 channel unsigned 8-bit YUV semi-planar format, with 4:2:0 sampling 
CU_AD_FORMAT_UINT16_SEMIPLANAR_420 = 0x54
    3 channel unsigned 16-bit YUV semi-planar format, with 4:2:0 sampling 
CU_AD_FORMAT_UINT8_SEMIPLANAR_422 = 0x55
    3 channel unsigned 8-bit YUV semi-planar format, with 4:2:2 sampling 
CU_AD_FORMAT_UINT16_SEMIPLANAR_422 = 0x56
    3 channel unsigned 16-bit YUV semi-planar format, with 4:2:2 sampling 
CU_AD_FORMAT_UINT8_SEMIPLANAR_444 = 0x57
    3 channel unsigned 8-bit YUV semi-planar format, with 4:4:4 sampling 
CU_AD_FORMAT_UINT16_SEMIPLANAR_444 = 0x58
    3 channel unsigned 16-bit YUV semi-planar format, with 4:4:4 sampling 
CU_AD_FORMAT_UINT8_PLANAR_420 = 0x59
    3 channel unsigned 8-bit YUV planar format, with 4:2:0 sampling 
CU_AD_FORMAT_UINT16_PLANAR_420 = 0x5a
    3 channel unsigned 16-bit YUV planar format, with 4:2:0 sampling 
CU_AD_FORMAT_UINT8_PLANAR_422 = 0x5b
    3 channel unsigned 8-bit YUV planar format, with 4:2:2 sampling 
CU_AD_FORMAT_UINT16_PLANAR_422 = 0x5c
    3 channel unsigned 16-bit YUV planar format, with 4:2:2 sampling 
CU_AD_FORMAT_UINT8_PLANAR_444 = 0x5d
    3 channel unsigned 8-bit YUV planar format, with 4:4:4 sampling 
CU_AD_FORMAT_UINT16_PLANAR_444 = 0x5e
    3 channel unsigned 16-bit YUV planar format, with 4:4:4 sampling 
CU_AD_FORMAT_MAX = 0x7FFFFFFF
    

enum CUasyncNotificationType
    

Types of async notification that can be sent 

######  Values 

CU_ASYNC_NOTIFICATION_TYPE_OVER_BUDGET = 0x1
    Sent when the process has exceeded its device memory budget 

enum CUatomicOperation
    

CUDA-valid Atomic Operations 

######  Values 

CU_ATOMIC_OPERATION_INTEGER_ADD = 0
    
CU_ATOMIC_OPERATION_INTEGER_MIN = 1
    
CU_ATOMIC_OPERATION_INTEGER_MAX = 2
    
CU_ATOMIC_OPERATION_INTEGER_INCREMENT = 3
    
CU_ATOMIC_OPERATION_INTEGER_DECREMENT = 4
    
CU_ATOMIC_OPERATION_AND = 5
    
CU_ATOMIC_OPERATION_OR = 6
    
CU_ATOMIC_OPERATION_XOR = 7
    
CU_ATOMIC_OPERATION_EXCHANGE = 8
    
CU_ATOMIC_OPERATION_CAS = 9
    
CU_ATOMIC_OPERATION_FLOAT_ADD = 10
    
CU_ATOMIC_OPERATION_FLOAT_MIN = 11
    
CU_ATOMIC_OPERATION_FLOAT_MAX = 12
    
CU_ATOMIC_OPERATION_MAX
    

enum CUatomicOperationCapability
    

CUDA-valid Atomic Operation capabilities 

######  Values 

CU_ATOMIC_CAPABILITY_SIGNED = 1u<<0
    
CU_ATOMIC_CAPABILITY_UNSIGNED = 1u<<1
    
CU_ATOMIC_CAPABILITY_REDUCTION = 1u<<2
    
CU_ATOMIC_CAPABILITY_SCALAR_32 = 1u<<3
    
CU_ATOMIC_CAPABILITY_SCALAR_64 = 1u<<4
    
CU_ATOMIC_CAPABILITY_SCALAR_128 = 1u<<5
    
CU_ATOMIC_CAPABILITY_VECTOR_32x4 = 1u<<6
    

enum CUclusterSchedulingPolicy
    

Cluster scheduling policies. These may be passed to [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function.") or [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")

######  Values 

CU_CLUSTER_SCHEDULING_POLICY_DEFAULT = 0
    the default policy 
CU_CLUSTER_SCHEDULING_POLICY_SPREAD = 1
    spread the blocks within a cluster to the SMs 
CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING = 2
    allow the hardware to load-balance the blocks in a cluster to the SMs 

enum CUcomputemode
    

Compute Modes 

######  Values 

CU_COMPUTEMODE_DEFAULT = 0
    Default compute mode (Multiple contexts allowed per device) 
CU_COMPUTEMODE_PROHIBITED = 2
    Compute-prohibited mode (No contexts can be created on this device at this time) 
CU_COMPUTEMODE_EXCLUSIVE_PROCESS = 3
    Compute-exclusive-process mode (Only one context used by a single process can be present on this device at a time) 

enum CUctx_flags
    

Context creation flags 

######  Values 

CU_CTX_SCHED_AUTO = 0x00
    Automatic scheduling 
CU_CTX_SCHED_SPIN = 0x01
    Set spin as default scheduling 
CU_CTX_SCHED_YIELD = 0x02
    Set yield as default scheduling 
CU_CTX_SCHED_BLOCKING_SYNC = 0x04
    Set blocking synchronization as default scheduling 
CU_CTX_BLOCKING_SYNC = 0x04
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000051)

This flag was deprecated as of CUDA 4.0 and was replaced with [CU_CTX_SCHED_BLOCKING_SYNC](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg9f889e28a45a295b5c8ce13aa05f6cd462aebfe6432ade3feb32f1a409027852). 

Set blocking synchronization as default scheduling 

CU_CTX_SCHED_MASK = 0x07
    
CU_CTX_MAP_HOST = 0x08
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000052)

This flag was deprecated as of CUDA 11.0 and it no longer has any effect. All contexts as of CUDA 3.2 behave as though the flag is enabled. 

CU_CTX_LMEM_RESIZE_TO_MAX = 0x10
    Keep local memory allocation after launch 
CU_CTX_COREDUMP_ENABLE = 0x20
    Trigger coredumps from exceptions in this context 
CU_CTX_USER_COREDUMP_ENABLE = 0x40
    Enable user pipe to trigger coredumps in this context 
CU_CTX_SYNC_MEMOPS = 0x80
    Ensure synchronous memory operations on this context will synchronize 
CU_CTX_FLAGS_MASK = 0xFF
    

enum CUdeviceNumaConfig
    

CUDA device NUMA configuration 

######  Values 

CU_DEVICE_NUMA_CONFIG_NONE = 0
    The GPU is not a NUMA node 
CU_DEVICE_NUMA_CONFIG_NUMA_NODE
    The GPU is a NUMA node, CU_DEVICE_ATTRIBUTE_NUMA_ID contains its NUMA ID 

enum CUdevice_P2PAttribute
    

P2P Attributes 

######  Values 

CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK = 0x01
    A relative value indicating the performance of the link between two devices 
CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED = 0x02
    P2P Access is enable 
CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED = 0x03
    All CUDA-valid atomic operation over the link are supported 
CU_DEVICE_P2P_ATTRIBUTE_ACCESS_ACCESS_SUPPORTED = 0x04
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000069)

use CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED instead 

CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED = 0x04
    Accessing CUDA arrays over the link supported 
CU_DEVICE_P2P_ATTRIBUTE_ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED = 0x05
    Only some CUDA-valid atomic operations over the link are supported. 

enum CUdevice_attribute
    

Device properties 

######  Values 

CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 1
    Maximum number of threads per block 
CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X = 2
    Maximum block dimension X 
CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y = 3
    Maximum block dimension Y 
CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z = 4
    Maximum block dimension Z 
CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X = 5
    Maximum grid dimension X 
CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y = 6
    Maximum grid dimension Y 
CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z = 7
    Maximum grid dimension Z 
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK = 8
    Maximum shared memory available per block in bytes 
CU_DEVICE_ATTRIBUTE_SHARED_MEMORY_PER_BLOCK = 8
    Deprecated, use CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK 
CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY = 9
    Memory available on device for __constant__ variables in a CUDA C kernel in bytes 
CU_DEVICE_ATTRIBUTE_WARP_SIZE = 10
    Warp size in threads 
CU_DEVICE_ATTRIBUTE_MAX_PITCH = 11
    Maximum pitch in bytes allowed by memory copies 
CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 12
    Maximum number of 32-bit registers available per block 
CU_DEVICE_ATTRIBUTE_REGISTERS_PER_BLOCK = 12
    Deprecated, use CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK 
CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13
    Typical clock frequency in kilohertz 
CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT = 14
    Alignment requirement for textures 
CU_DEVICE_ATTRIBUTE_GPU_OVERLAP = 15
    Device can possibly copy memory and execute a kernel concurrently. Deprecated. Use instead CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT. 
CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
    Number of multiprocessors on device 
CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT = 17
    Specifies whether there is a run time limit on kernels 
CU_DEVICE_ATTRIBUTE_INTEGRATED = 18
    Device is integrated with host memory 
CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY = 19
    Device can map host memory into CUDA address space 
CU_DEVICE_ATTRIBUTE_COMPUTE_MODE = 20
    Compute mode (See [CUcomputemode](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g637aab2eadb52e1c1c048b8bad9592d1) for details) 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH = 21
    Maximum 1D texture width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH = 22
    Maximum 2D texture width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT = 23
    Maximum 2D texture height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH = 24
    Maximum 3D texture width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT = 25
    Maximum 3D texture height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH = 26
    Maximum 3D texture depth 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH = 27
    Maximum 2D layered texture width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT = 28
    Maximum 2D layered texture height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS = 29
    Maximum layers in a 2D layered texture 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_WIDTH = 27
    Deprecated, use CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_HEIGHT = 28
    Deprecated, use CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_ARRAY_NUMSLICES = 29
    Deprecated, use CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS 
CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT = 30
    Alignment requirement for surfaces 
CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS = 31
    Device can possibly execute multiple kernels concurrently 
CU_DEVICE_ATTRIBUTE_ECC_ENABLED = 32
    Device has ECC support enabled 
CU_DEVICE_ATTRIBUTE_PCI_BUS_ID = 33
    PCI bus ID of the device 
CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID = 34
    PCI device ID of the device 
CU_DEVICE_ATTRIBUTE_TCC_DRIVER = 35
    Device is using TCC driver model 
CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36
    Peak memory clock frequency in kilohertz 
CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37
    Global memory bus width in bits 
CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
    Size of L2 cache in bytes 
CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39
    Maximum resident threads per multiprocessor 
CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT = 40
    Number of asynchronous engines 
CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41
    Device shares a unified address space with the host 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH = 42
    Maximum 1D layered texture width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS = 43
    Maximum layers in a 1D layered texture 
CU_DEVICE_ATTRIBUTE_CAN_TEX2D_GATHER = 44
    Deprecated, do not use. 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_WIDTH = 45
    Maximum 2D texture width if CUDA_ARRAY3D_TEXTURE_GATHER is set 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_HEIGHT = 46
    Maximum 2D texture height if CUDA_ARRAY3D_TEXTURE_GATHER is set 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE = 47
    Alternate maximum 3D texture width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE = 48
    Alternate maximum 3D texture height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE = 49
    Alternate maximum 3D texture depth 
CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID = 50
    PCI domain ID of the device 
CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT = 51
    Pitch alignment requirement for textures 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_WIDTH = 52
    Maximum cubemap texture width/height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH = 53
    Maximum cubemap layered texture width/height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS = 54
    Maximum layers in a cubemap layered texture 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_WIDTH = 55
    Maximum 1D surface width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH = 56
    Maximum 2D surface width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT = 57
    Maximum 2D surface height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_WIDTH = 58
    Maximum 3D surface width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_HEIGHT = 59
    Maximum 3D surface height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_DEPTH = 60
    Maximum 3D surface depth 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_WIDTH = 61
    Maximum 1D layered surface width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_LAYERS = 62
    Maximum layers in a 1D layered surface 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_WIDTH = 63
    Maximum 2D layered surface width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_HEIGHT = 64
    Maximum 2D layered surface height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_LAYERS = 65
    Maximum layers in a 2D layered surface 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_WIDTH = 66
    Maximum cubemap surface width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH = 67
    Maximum cubemap layered surface width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS = 68
    Maximum layers in a cubemap layered surface 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LINEAR_WIDTH = 69
    Deprecated, do not use. Use [cudaDeviceGetTexture1DLinearMaxWidth()](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g45f0345fd7a3697d0766596593920f61) or [cuDeviceGetTexture1DLinearMaxWidth()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1gb41b3a675bae9932bffa1c0ae969b1e0 "Returns the maximum number of elements allocatable in a 1D linear texture for a given texture element size.") instead. 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_WIDTH = 70
    Maximum 2D linear texture width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_HEIGHT = 71
    Maximum 2D linear texture height 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_PITCH = 72
    Maximum 2D linear texture pitch in bytes 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH = 73
    Maximum mipmapped 2D texture width 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT = 74
    Maximum mipmapped 2D texture height 
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
    Major compute capability version number 
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
    Minor compute capability version number 
CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH = 77
    Maximum mipmapped 1D texture width 
CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED = 78
    Device supports stream priorities 
CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED = 79
    Device supports caching globals in L1 
CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED = 80
    Device supports caching locals in L1 
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81
    Maximum shared memory available per multiprocessor in bytes 
CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR = 82
    Maximum number of 32-bit registers available per multiprocessor 
CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY = 83
    Device can allocate managed memory on this system 
CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD = 84
    Device is on a multi-GPU board 
CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID = 85
    Unique id for a group of devices on the same multi-GPU board 
CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED = 86
    Link between the device and the host supports all native atomic operations 
CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO = 87
    Ratio of single precision performance (in floating-point operations per second) to double precision performance 
CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS = 88
    Device supports coherently accessing pageable memory without calling cudaHostRegister on it 
CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS = 89
    Device can coherently access managed memory concurrently with the CPU 
CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED = 90
    Device supports compute preemption. 
CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM = 91
    Device can access host registered memory at the same virtual address as the CPU 
CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1 = 92
    Deprecated, along with v1 MemOps API, [cuStreamBatchMemOp](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g764c442de9b671f9dec856e8ae531ed1 "Batch operations to synchronize the stream via memory operations.") and related APIs are supported. 
CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1 = 93
    Deprecated, along with v1 MemOps API, 64-bit operations are supported in [cuStreamBatchMemOp](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g764c442de9b671f9dec856e8ae531ed1 "Batch operations to synchronize the stream via memory operations.") and related APIs. 
CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1 = 94
    Deprecated, along with v1 MemOps API, [CU_STREAM_WAIT_VALUE_NOR](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggf16864e8693d888f8178067470001b212f10c357c1882ae7b0b947225c1a0d55) is supported. 
CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 95
    Device supports launching cooperative kernels via [cuLaunchCooperativeKernel](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g06d753134145c4584c0c62525c1894cb "Launches a CUDA function CUfunction or a CUDA kernel CUkernel where thread blocks can cooperate and synchronize as they execute.")
CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH = 96
    Deprecated, [cuLaunchCooperativeKernelMultiDevice](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC__DEPRECATED.html#group__CUDA__EXEC__DEPRECATED_1g1d34025bc4f8fcec82fbcfc18d07a6e2 "Launches CUDA functions on multiple devices where thread blocks can cooperate and synchronize as they execute.") is deprecated. 
CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
    Maximum optin shared memory per block. That is shared memory that is available for dynamic allocation or static allocation (including architecture specific static shared memory) on this device but is not guaranteed to be portable. 
CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES = 98
    The [CU_STREAM_WAIT_VALUE_FLUSH](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggf16864e8693d888f8178067470001b215dd93e7173619c943fae495568f4d771) flag and the [CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggb257b534afdb704b6ebdb99c16a5b292d4e126a89b57ebf4a213ee1774ed103f) MemOp are supported on the device. See [Stream Memory Operations](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP) for additional details. 
CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED = 99
    Device supports host memory registration via [cudaHostRegister](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html#group__CUDART__MEMORY_1ge8d5c17670f16ac4fc8fcb4181cb490c). 
CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES = 100
    Device accesses pageable memory via the host's page tables. 
CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST = 101
    The host can directly access managed memory on the device without migration. 
CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED = 102
    Deprecated, Use CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED 
CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
    Device supports virtual memory management APIs like [cuMemAddressReserve](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1ge489256c107df2a07ddf96d80c86cd9b "Allocate an address range reservation."), [cuMemCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g899d69a862bba36449789c64b430dc7c "Create a CUDA memory handle representing a memory allocation of a given size described by the given properties."), [cuMemMap](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1gff1d395423af5c5c75375516959dae56 "Maps an allocation handle to a reserved virtual address range.") and related APIs 
CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED = 103
    Device supports exporting memory to a posix file descriptor with [cuMemExportToShareableHandle](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g633f273b155815f23c1d70e7d9384c56 "Exports an allocation to a requested shareable handle type."), if requested via [cuMemCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g899d69a862bba36449789c64b430dc7c "Create a CUDA memory handle representing a memory allocation of a given size described by the given properties.")
CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED = 104
    Device supports exporting memory to a Win32 NT handle with [cuMemExportToShareableHandle](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g633f273b155815f23c1d70e7d9384c56 "Exports an allocation to a requested shareable handle type."), if requested via [cuMemCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g899d69a862bba36449789c64b430dc7c "Create a CUDA memory handle representing a memory allocation of a given size described by the given properties.")
CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED = 105
    Device supports exporting memory to a Win32 KMT handle with [cuMemExportToShareableHandle](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g633f273b155815f23c1d70e7d9384c56 "Exports an allocation to a requested shareable handle type."), if requested via [cuMemCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g899d69a862bba36449789c64b430dc7c "Create a CUDA memory handle representing a memory allocation of a given size described by the given properties.")
CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR = 106
    Maximum number of blocks per multiprocessor 
CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED = 107
    Device supports compression of memory 
CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
    Maximum L2 persisting lines capacity setting in bytes. 
CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109
    Maximum value of [CUaccessPolicyWindow::num_bytes](https://docs.nvidia.com/cuda/cuda-driver-api/structCUaccessPolicyWindow__v1.html#structCUaccessPolicyWindow__v1_179ee4c983788bc68605d42aee2701eec). 
CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED = 110
    Device supports specifying the GPUDirect RDMA flag with [cuMemCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g899d69a862bba36449789c64b430dc7c "Create a CUDA memory handle representing a memory allocation of a given size described by the given properties.")
CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK = 111
    Shared memory reserved by CUDA driver per block in bytes 
CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED = 112
    Device supports sparse CUDA arrays and sparse CUDA mipmapped arrays 
CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED = 113
    Device supports using the [cuMemHostRegister](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1gf0a9fe11544326dabd743b7aa6b54223 "Registers an existing host memory range for use by CUDA.") flag CU_MEMHOSTERGISTER_READ_ONLY to register memory that must be mapped as read-only to the GPU 
CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED = 114
    External timeline semaphore interop is supported on the device 
CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED = 115
    Device supports using the [cuMemAllocAsync](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MALLOC__ASYNC.html#group__CUDA__MALLOC__ASYNC_1g13413273e84a641bce1929eae9e6501f "Allocates memory with stream ordered semantics.") and cuMemPool family of APIs 
CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED = 116
    Device supports GPUDirect RDMA APIs, like nvidia_p2p_get_pages (see <https://docs.nvidia.com/cuda/gpudirect-rdma> for more information) 
CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS = 117
    The returned attribute shall be interpreted as a bitmask, where the individual bits are described by the [CUflushGPUDirectRDMAWritesOptions](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gf34334d1d6892847a5d05be7ca8db3c6) enum 
CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING = 118
    GPUDirect RDMA writes to the device do not need to be flushed for consumers within the scope indicated by the returned attribute. See [CUGPUDirectRDMAWritesOrdering](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g8d647023012ffc318ce86814fec05376) for the numerical values returned here. 
CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES = 119
    Handle types supported with mempool based IPC 
CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH = 120
    Indicates device supports cluster launch 
CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED = 121
    Device supports deferred mapping CUDA arrays and CUDA mipmapped arrays 
CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS = 122
    64-bit operations are supported in [cuStreamBatchMemOp](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g764c442de9b671f9dec856e8ae531ed1 "Batch operations to synchronize the stream via memory operations.") and related MemOp APIs. 
CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR = 123
    [CU_STREAM_WAIT_VALUE_NOR](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggf16864e8693d888f8178067470001b212f10c357c1882ae7b0b947225c1a0d55) is supported by MemOp APIs. 
CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED = 124
    Device supports buffer sharing with dma_buf mechanism. 
CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED = 125
    Device supports IPC Events. 
CU_DEVICE_ATTRIBUTE_MEM_SYNC_DOMAIN_COUNT = 126
    Number of memory domains the device supports. 
CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS_SUPPORTED = 127
    Device supports accessing memory using Tensor Map. 
CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = 128
    Device supports exporting memory to a fabric handle with [cuMemExportToShareableHandle()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g633f273b155815f23c1d70e7d9384c56 "Exports an allocation to a requested shareable handle type.") or requested with [cuMemCreate()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g899d69a862bba36449789c64b430dc7c "Create a CUDA memory handle representing a memory allocation of a given size described by the given properties.")
CU_DEVICE_ATTRIBUTE_UNIFIED_FUNCTION_POINTERS = 129
    Device supports unified function pointers. 
CU_DEVICE_ATTRIBUTE_NUMA_CONFIG = 130
    NUMA configuration of a device: value is of type [CUdeviceNumaConfig](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gbd735e21702c410355167e04d3362eab) enum 
CU_DEVICE_ATTRIBUTE_NUMA_ID = 131
    NUMA node ID of the GPU memory 
CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED = 132
    Device supports switch multicast and reduction operations. 
CU_DEVICE_ATTRIBUTE_MPS_ENABLED = 133
    Indicates if contexts created on this device will be shared via MPS 
CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = 134
    NUMA ID of the host node closest to the device. Returns -1 when system does not support NUMA. 
CU_DEVICE_ATTRIBUTE_D3D12_CIG_SUPPORTED = 135
    Device supports CIG with D3D12. 
CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK = 136
    The returned valued shall be interpreted as a bitmask, where the individual bits are described by the [CUmemDecompressAlgorithm](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g6c015495b909c100e19cd4ddafceee91 "Bitmasks for CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK.") enum. 
CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_MAXIMUM_LENGTH = 137
    The returned valued is the maximum length in bytes of a single decompress operation that is allowed. 
CU_DEVICE_ATTRIBUTE_VULKAN_CIG_SUPPORTED = 138
    Device supports CIG with Vulkan. 
CU_DEVICE_ATTRIBUTE_GPU_PCI_DEVICE_ID = 139
    The combined 16-bit PCI device ID and 16-bit PCI vendor ID. 
CU_DEVICE_ATTRIBUTE_GPU_PCI_SUBSYSTEM_ID = 140
    The combined 16-bit PCI subsystem ID and 16-bit PCI subsystem vendor ID. 
CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 141
    Device supports HOST_NUMA location with the virtual memory management APIs like [cuMemCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g899d69a862bba36449789c64b430dc7c "Create a CUDA memory handle representing a memory allocation of a given size described by the given properties."), [cuMemMap](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1gff1d395423af5c5c75375516959dae56 "Maps an allocation handle to a reserved virtual address range.") and related APIs 
CU_DEVICE_ATTRIBUTE_HOST_NUMA_MEMORY_POOLS_SUPPORTED = 142
    Device supports HOST_NUMA location with the [cuMemAllocAsync](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MALLOC__ASYNC.html#group__CUDA__MALLOC__ASYNC_1g13413273e84a641bce1929eae9e6501f "Allocates memory with stream ordered semantics.") and cuMemPool family of APIs 
CU_DEVICE_ATTRIBUTE_HOST_NUMA_MULTINODE_IPC_SUPPORTED = 143
    Device supports HOST_NUMA location IPC between nodes in a multi-node system. 
CU_DEVICE_ATTRIBUTE_HOST_MEMORY_POOLS_SUPPORTED = 144
    Device suports HOST location with the [cuMemAllocAsync](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MALLOC__ASYNC.html#group__CUDA__MALLOC__ASYNC_1g13413273e84a641bce1929eae9e6501f "Allocates memory with stream ordered semantics.") and cuMemPool family of APIs 
CU_DEVICE_ATTRIBUTE_HOST_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 145
    Device supports HOST location with the virtual memory management APIs like [cuMemCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1g899d69a862bba36449789c64b430dc7c "Create a CUDA memory handle representing a memory allocation of a given size described by the given properties."), [cuMemMap](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html#group__CUDA__VA_1gff1d395423af5c5c75375516959dae56 "Maps an allocation handle to a reserved virtual address range.") and related APIs 
CU_DEVICE_ATTRIBUTE_HOST_ALLOC_DMA_BUF_SUPPORTED = 146
    Device supports page-locked host memory buffer sharing with dma_buf mechanism. 
CU_DEVICE_ATTRIBUTE_ONLY_PARTIAL_HOST_NATIVE_ATOMIC_SUPPORTED = 147
    Link between the device and the host supports only some native atomic operations 
CU_DEVICE_ATTRIBUTE_ATOMIC_REDUCTION_SUPPORTED = 148
    Device supports atomic reduction operations in stream batch memory operations 
CU_DEVICE_ATTRIBUTE_D3D12_CIG_STREAMS_SUPPORTED = 151
    Device supports CIG streams with D3D12 
CU_DEVICE_ATTRIBUTE_DMA_BUF_MMAP_SUPPORTED = 152
    Device supports mmap() of dmabuf file descriptors for CUDA device memory allocations 
CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED = 153
    Device supports unicast logical endpoints 
CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_MULTICAST_SUPPORTED = 154
    Device supports multicast logical endpoints 
CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED = 155
    Device supports counted operations via logical endpoints 
CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_ACCESS_ON_OWNER_DEVICE_SUPPORTED = 156
    Device supports unicast logical endpoint access on the owner device 
CU_DEVICE_ATTRIBUTE_MAX
    

enum CUdriverProcAddressQueryResult
    

Flags to indicate search status. For more details see [cuGetProcAddress](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DRIVER__ENTRY__POINT.html#group__CUDA__DRIVER__ENTRY__POINT_1gcae5adad00590572ab35b2508c2d6e0d "Returns the requested driver API function pointer.")

######  Values 

CU_GET_PROC_ADDRESS_SUCCESS = 0
    Symbol was succesfully found 
CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND = 1
    Symbol was not found in search 
CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT = 2
    Symbol was found but version supplied was not sufficient 

enum CUdriverProcAddress_flags
    

Flags to specify search options. For more details see [cuGetProcAddress](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DRIVER__ENTRY__POINT.html#group__CUDA__DRIVER__ENTRY__POINT_1gcae5adad00590572ab35b2508c2d6e0d "Returns the requested driver API function pointer.")

######  Values 

CU_GET_PROC_ADDRESS_DEFAULT = 0
    Default search mode for driver symbols. 
CU_GET_PROC_ADDRESS_LEGACY_STREAM = 1<<0
    Search for legacy versions of driver symbols. 
CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM = 1<<1
    Search for per-thread versions of driver symbols. 

enum CUeglColorFormat
    

CUDA EGL Color Format - The different planar and multiplanar formats currently supported for CUDA_EGL interops. Three channel formats are currently not supported for [CU_EGL_FRAME_TYPE_ARRAY](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggec3f4a4e1a5785b1aa0fcc209cd47c38c02019e2bb4a56d31db30925d567d101)

######  Values 

CU_EGL_COLOR_FORMAT_YUV420_PLANAR = 0x00
    Y, U, V in three surfaces, each in a separate surface, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YUV420_SEMIPLANAR = 0x01
    Y, UV in two surfaces (UV as one surface) with VU byte ordering, width, height ratio same as YUV420Planar. 
CU_EGL_COLOR_FORMAT_YUV422_PLANAR = 0x02
    Y, U, V each in a separate surface, U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YUV422_SEMIPLANAR = 0x03
    Y, UV in two surfaces with VU byte ordering, width, height ratio same as YUV422Planar. 
CU_EGL_COLOR_FORMAT_RGB = 0x04
    R/G/B three channels in one surface with BGR byte ordering. Only pitch linear format supported. 
CU_EGL_COLOR_FORMAT_BGR = 0x05
    R/G/B three channels in one surface with RGB byte ordering. Only pitch linear format supported. 
CU_EGL_COLOR_FORMAT_ARGB = 0x06
    R/G/B/A four channels in one surface with BGRA byte ordering. 
CU_EGL_COLOR_FORMAT_RGBA = 0x07
    R/G/B/A four channels in one surface with ABGR byte ordering. 
CU_EGL_COLOR_FORMAT_L = 0x08
    single luminance channel in one surface. 
CU_EGL_COLOR_FORMAT_R = 0x09
    single color channel in one surface. 
CU_EGL_COLOR_FORMAT_YUV444_PLANAR = 0x0A
    Y, U, V in three surfaces, each in a separate surface, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YUV444_SEMIPLANAR = 0x0B
    Y, UV in two surfaces (UV as one surface) with VU byte ordering, width, height ratio same as YUV444Planar. 
CU_EGL_COLOR_FORMAT_YUYV_422 = 0x0C
    Y, U, V in one surface, interleaved as UYVY in one channel. 
CU_EGL_COLOR_FORMAT_UYVY_422 = 0x0D
    Y, U, V in one surface, interleaved as YUYV in one channel. 
CU_EGL_COLOR_FORMAT_ABGR = 0x0E
    R/G/B/A four channels in one surface with RGBA byte ordering. 
CU_EGL_COLOR_FORMAT_BGRA = 0x0F
    R/G/B/A four channels in one surface with ARGB byte ordering. 
CU_EGL_COLOR_FORMAT_A = 0x10
    Alpha color format - one channel in one surface. 
CU_EGL_COLOR_FORMAT_RG = 0x11
    R/G color format - two channels in one surface with GR byte ordering 
CU_EGL_COLOR_FORMAT_AYUV = 0x12
    Y, U, V, A four channels in one surface, interleaved as VUYA. 
CU_EGL_COLOR_FORMAT_YVU444_SEMIPLANAR = 0x13
    Y, VU in two surfaces (VU as one surface) with UV byte ordering, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YVU422_SEMIPLANAR = 0x14
    Y, VU in two surfaces (VU as one surface) with UV byte ordering, U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YVU420_SEMIPLANAR = 0x15
    Y, VU in two surfaces (VU as one surface) with UV byte ordering, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_444_SEMIPLANAR = 0x16
    Y10, V10U10 in two surfaces (VU as one surface) with UV byte ordering, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_420_SEMIPLANAR = 0x17
    Y10, V10U10 in two surfaces (VU as one surface) with UV byte ordering, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y12V12U12_444_SEMIPLANAR = 0x18
    Y12, V12U12 in two surfaces (VU as one surface) with UV byte ordering, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_Y12V12U12_420_SEMIPLANAR = 0x19
    Y12, V12U12 in two surfaces (VU as one surface) with UV byte ordering, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_VYUY_ER = 0x1A
    Extended Range Y, U, V in one surface, interleaved as YVYU in one channel. 
CU_EGL_COLOR_FORMAT_UYVY_ER = 0x1B
    Extended Range Y, U, V in one surface, interleaved as YUYV in one channel. 
CU_EGL_COLOR_FORMAT_YUYV_ER = 0x1C
    Extended Range Y, U, V in one surface, interleaved as UYVY in one channel. 
CU_EGL_COLOR_FORMAT_YVYU_ER = 0x1D
    Extended Range Y, U, V in one surface, interleaved as VYUY in one channel. 
CU_EGL_COLOR_FORMAT_YUV_ER = 0x1E
    Extended Range Y, U, V three channels in one surface, interleaved as VUY. Only pitch linear format supported. 
CU_EGL_COLOR_FORMAT_YUVA_ER = 0x1F
    Extended Range Y, U, V, A four channels in one surface, interleaved as AVUY. 
CU_EGL_COLOR_FORMAT_AYUV_ER = 0x20
    Extended Range Y, U, V, A four channels in one surface, interleaved as VUYA. 
CU_EGL_COLOR_FORMAT_YUV444_PLANAR_ER = 0x21
    Extended Range Y, U, V in three surfaces, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YUV422_PLANAR_ER = 0x22
    Extended Range Y, U, V in three surfaces, U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YUV420_PLANAR_ER = 0x23
    Extended Range Y, U, V in three surfaces, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YUV444_SEMIPLANAR_ER = 0x24
    Extended Range Y, UV in two surfaces (UV as one surface) with VU byte ordering, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YUV422_SEMIPLANAR_ER = 0x25
    Extended Range Y, UV in two surfaces (UV as one surface) with VU byte ordering, U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YUV420_SEMIPLANAR_ER = 0x26
    Extended Range Y, UV in two surfaces (UV as one surface) with VU byte ordering, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YVU444_PLANAR_ER = 0x27
    Extended Range Y, V, U in three surfaces, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YVU422_PLANAR_ER = 0x28
    Extended Range Y, V, U in three surfaces, U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YVU420_PLANAR_ER = 0x29
    Extended Range Y, V, U in three surfaces, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YVU444_SEMIPLANAR_ER = 0x2A
    Extended Range Y, VU in two surfaces (VU as one surface) with UV byte ordering, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YVU422_SEMIPLANAR_ER = 0x2B
    Extended Range Y, VU in two surfaces (VU as one surface) with UV byte ordering, U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YVU420_SEMIPLANAR_ER = 0x2C
    Extended Range Y, VU in two surfaces (VU as one surface) with UV byte ordering, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_BAYER_RGGB = 0x2D
    Bayer format - one channel in one surface with interleaved RGGB ordering. 
CU_EGL_COLOR_FORMAT_BAYER_BGGR = 0x2E
    Bayer format - one channel in one surface with interleaved BGGR ordering. 
CU_EGL_COLOR_FORMAT_BAYER_GRBG = 0x2F
    Bayer format - one channel in one surface with interleaved GRBG ordering. 
CU_EGL_COLOR_FORMAT_BAYER_GBRG = 0x30
    Bayer format - one channel in one surface with interleaved GBRG ordering. 
CU_EGL_COLOR_FORMAT_BAYER10_RGGB = 0x31
    Bayer10 format - one channel in one surface with interleaved RGGB ordering. Out of 16 bits, 10 bits used 6 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER10_BGGR = 0x32
    Bayer10 format - one channel in one surface with interleaved BGGR ordering. Out of 16 bits, 10 bits used 6 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER10_GRBG = 0x33
    Bayer10 format - one channel in one surface with interleaved GRBG ordering. Out of 16 bits, 10 bits used 6 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER10_GBRG = 0x34
    Bayer10 format - one channel in one surface with interleaved GBRG ordering. Out of 16 bits, 10 bits used 6 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_RGGB = 0x35
    Bayer12 format - one channel in one surface with interleaved RGGB ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_BGGR = 0x36
    Bayer12 format - one channel in one surface with interleaved BGGR ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_GRBG = 0x37
    Bayer12 format - one channel in one surface with interleaved GRBG ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_GBRG = 0x38
    Bayer12 format - one channel in one surface with interleaved GBRG ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER14_RGGB = 0x39
    Bayer14 format - one channel in one surface with interleaved RGGB ordering. Out of 16 bits, 14 bits used 2 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER14_BGGR = 0x3A
    Bayer14 format - one channel in one surface with interleaved BGGR ordering. Out of 16 bits, 14 bits used 2 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER14_GRBG = 0x3B
    Bayer14 format - one channel in one surface with interleaved GRBG ordering. Out of 16 bits, 14 bits used 2 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER14_GBRG = 0x3C
    Bayer14 format - one channel in one surface with interleaved GBRG ordering. Out of 16 bits, 14 bits used 2 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER20_RGGB = 0x3D
    Bayer20 format - one channel in one surface with interleaved RGGB ordering. Out of 32 bits, 20 bits used 12 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER20_BGGR = 0x3E
    Bayer20 format - one channel in one surface with interleaved BGGR ordering. Out of 32 bits, 20 bits used 12 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER20_GRBG = 0x3F
    Bayer20 format - one channel in one surface with interleaved GRBG ordering. Out of 32 bits, 20 bits used 12 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER20_GBRG = 0x40
    Bayer20 format - one channel in one surface with interleaved GBRG ordering. Out of 32 bits, 20 bits used 12 bits No-op. 
CU_EGL_COLOR_FORMAT_YVU444_PLANAR = 0x41
    Y, V, U in three surfaces, each in a separate surface, U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YVU422_PLANAR = 0x42
    Y, V, U in three surfaces, each in a separate surface, U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_YVU420_PLANAR = 0x43
    Y, V, U in three surfaces, each in a separate surface, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_BAYER_ISP_RGGB = 0x44
    Nvidia proprietary Bayer ISP format - one channel in one surface with interleaved RGGB ordering and mapped to opaque integer datatype. 
CU_EGL_COLOR_FORMAT_BAYER_ISP_BGGR = 0x45
    Nvidia proprietary Bayer ISP format - one channel in one surface with interleaved BGGR ordering and mapped to opaque integer datatype. 
CU_EGL_COLOR_FORMAT_BAYER_ISP_GRBG = 0x46
    Nvidia proprietary Bayer ISP format - one channel in one surface with interleaved GRBG ordering and mapped to opaque integer datatype. 
CU_EGL_COLOR_FORMAT_BAYER_ISP_GBRG = 0x47
    Nvidia proprietary Bayer ISP format - one channel in one surface with interleaved GBRG ordering and mapped to opaque integer datatype. 
CU_EGL_COLOR_FORMAT_BAYER_BCCR = 0x48
    Bayer format - one channel in one surface with interleaved BCCR ordering. 
CU_EGL_COLOR_FORMAT_BAYER_RCCB = 0x49
    Bayer format - one channel in one surface with interleaved RCCB ordering. 
CU_EGL_COLOR_FORMAT_BAYER_CRBC = 0x4A
    Bayer format - one channel in one surface with interleaved CRBC ordering. 
CU_EGL_COLOR_FORMAT_BAYER_CBRC = 0x4B
    Bayer format - one channel in one surface with interleaved CBRC ordering. 
CU_EGL_COLOR_FORMAT_BAYER10_CCCC = 0x4C
    Bayer10 format - one channel in one surface with interleaved CCCC ordering. Out of 16 bits, 10 bits used 6 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_BCCR = 0x4D
    Bayer12 format - one channel in one surface with interleaved BCCR ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_RCCB = 0x4E
    Bayer12 format - one channel in one surface with interleaved RCCB ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_CRBC = 0x4F
    Bayer12 format - one channel in one surface with interleaved CRBC ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_CBRC = 0x50
    Bayer12 format - one channel in one surface with interleaved CBRC ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_BAYER12_CCCC = 0x51
    Bayer12 format - one channel in one surface with interleaved CCCC ordering. Out of 16 bits, 12 bits used 4 bits No-op. 
CU_EGL_COLOR_FORMAT_Y = 0x52
    Color format for single Y plane. 
CU_EGL_COLOR_FORMAT_YUV420_SEMIPLANAR_2020 = 0x53
    Y, UV in two surfaces (UV as one surface) U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YVU420_SEMIPLANAR_2020 = 0x54
    Y, VU in two surfaces (VU as one surface) U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YUV420_PLANAR_2020 = 0x55
    Y, U, V each in a separate surface, U/V width = 1/2 Y width, U/V height= 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YVU420_PLANAR_2020 = 0x56
    Y, V, U each in a separate surface, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YUV420_SEMIPLANAR_709 = 0x57
    Y, UV in two surfaces (UV as one surface) U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YVU420_SEMIPLANAR_709 = 0x58
    Y, VU in two surfaces (VU as one surface) U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YUV420_PLANAR_709 = 0x59
    Y, U, V each in a separate surface, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_YVU420_PLANAR_709 = 0x5A
    Y, V, U each in a separate surface, U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_420_SEMIPLANAR_709 = 0x5B
    Y10, V10U10 in two surfaces (VU as one surface), U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_420_SEMIPLANAR_2020 = 0x5C
    Y10, V10U10 in two surfaces (VU as one surface), U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_422_SEMIPLANAR_2020 = 0x5D
    Y10, V10U10 in two surfaces(VU as one surface) U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_422_SEMIPLANAR = 0x5E
    Y10, V10U10 in two surfaces(VU as one surface) U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_422_SEMIPLANAR_709 = 0x5F
    Y10, V10U10 in two surfaces(VU as one surface) U/V width = 1/2 Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_Y_ER = 0x60
    Extended Range Color format for single Y plane. 
CU_EGL_COLOR_FORMAT_Y_709_ER = 0x61
    Extended Range Color format for single Y plane. 
CU_EGL_COLOR_FORMAT_Y10_ER = 0x62
    Extended Range Color format for single Y10 plane. 
CU_EGL_COLOR_FORMAT_Y10_709_ER = 0x63
    Extended Range Color format for single Y10 plane. 
CU_EGL_COLOR_FORMAT_Y12_ER = 0x64
    Extended Range Color format for single Y12 plane. 
CU_EGL_COLOR_FORMAT_Y12_709_ER = 0x65
    Extended Range Color format for single Y12 plane. 
CU_EGL_COLOR_FORMAT_YUVA = 0x66
    Y, U, V, A four channels in one surface, interleaved as AVUY. 
CU_EGL_COLOR_FORMAT_YUV = 0x67
    Y, U, V three channels in one surface, interleaved as VUY. Only pitch linear format supported. 
CU_EGL_COLOR_FORMAT_YVYU = 0x68
    Y, U, V in one surface, interleaved as YVYU in one channel. 
CU_EGL_COLOR_FORMAT_VYUY = 0x69
    Y, U, V in one surface, interleaved as VYUY in one channel. 
CU_EGL_COLOR_FORMAT_Y10V10U10_420_SEMIPLANAR_ER = 0x6A
    Extended Range Y10, V10U10 in two surfaces(VU as one surface) U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_420_SEMIPLANAR_709_ER = 0x6B
    Extended Range Y10, V10U10 in two surfaces(VU as one surface) U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_444_SEMIPLANAR_ER = 0x6C
    Extended Range Y10, V10U10 in two surfaces (VU as one surface) U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_Y10V10U10_444_SEMIPLANAR_709_ER = 0x6D
    Extended Range Y10, V10U10 in two surfaces (VU as one surface) U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_Y12V12U12_420_SEMIPLANAR_ER = 0x6E
    Extended Range Y12, V12U12 in two surfaces (VU as one surface) U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y12V12U12_420_SEMIPLANAR_709_ER = 0x6F
    Extended Range Y12, V12U12 in two surfaces (VU as one surface) U/V width = 1/2 Y width, U/V height = 1/2 Y height. 
CU_EGL_COLOR_FORMAT_Y12V12U12_444_SEMIPLANAR_ER = 0x70
    Extended Range Y12, V12U12 in two surfaces (VU as one surface) U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_Y12V12U12_444_SEMIPLANAR_709_ER = 0x71
    Extended Range Y12, V12U12 in two surfaces (VU as one surface) U/V width = Y width, U/V height = Y height. 
CU_EGL_COLOR_FORMAT_UYVY_709 = 0x72
    Y, U, V in one surface, interleaved as UYVY in one channel. 
CU_EGL_COLOR_FORMAT_UYVY_709_ER = 0x73
    Extended Range Y, U, V in one surface, interleaved as UYVY in one channel. 
CU_EGL_COLOR_FORMAT_UYVY_2020 = 0x74
    Y, U, V in one surface, interleaved as UYVY in one channel. 
CU_EGL_COLOR_FORMAT_MAX
    

enum CUeglFrameType
    

CUDA EglFrame type - array or pointer 

######  Values 

CU_EGL_FRAME_TYPE_ARRAY = 0
    Frame type CUDA array 
CU_EGL_FRAME_TYPE_PITCH = 1
    Frame type pointer 

enum CUeglResourceLocationFlags
    

Resource location flags- sysmem or vidmem

For CUDA context on iGPU, since video and system memory are equivalent - these flags will not have an effect on the execution.

For CUDA context on dGPU, applications can use the flag [CUeglResourceLocationFlags](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gf2804cd7cda3b8716c31ba620f644cd3) to give a hint about the desired location. 

[CU_EGL_RESOURCE_LOCATION_SYSMEM](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggf2804cd7cda3b8716c31ba620f644cd30033e7197256284919d4dd8f8a45482a) \- the frame data is made resident on the system memory to be accessed by CUDA. 

[CU_EGL_RESOURCE_LOCATION_VIDMEM](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggf2804cd7cda3b8716c31ba620f644cd3115dedc3b0a393b00d2c38d996daeedc) \- the frame data is made resident on the dedicated video memory to be accessed by CUDA. 

There may be an additional latency due to new allocation and data migration, if the frame is produced on a different memory. 

######  Values 

CU_EGL_RESOURCE_LOCATION_SYSMEM = 0x00
    Resource location sysmem 
CU_EGL_RESOURCE_LOCATION_VIDMEM = 0x01
    Resource location vidmem 

enum CUevent_flags
    

Event creation flags 

######  Values 

CU_EVENT_DEFAULT = 0x0
    Default event flag 
CU_EVENT_BLOCKING_SYNC = 0x1
    Event uses blocking synchronization 
CU_EVENT_DISABLE_TIMING = 0x2
    Event will not record timing data 
CU_EVENT_INTERPROCESS = 0x4
    Event is suitable for interprocess use. CU_EVENT_DISABLE_TIMING must be set 

enum CUevent_record_flags
    

Event record flags 

######  Values 

CU_EVENT_RECORD_DEFAULT = 0x0
    Default event record flag 
CU_EVENT_RECORD_EXTERNAL = 0x1
    When using stream capture, create an event record node instead of the default behavior. This flag is invalid when used outside of capture. 

enum CUevent_sched_flags
    

Event sched flags 

######  Values 

CU_EVENT_SCHED_AUTO = 0x00
    Automatic scheduling 
CU_EVENT_SCHED_SPIN = 0x01
    Set spin as default scheduling 
CU_EVENT_SCHED_YIELD = 0x02
    Set yield as default scheduling 
CU_EVENT_SCHED_BLOCKING_SYNC = 0x04
    Set blocking synchronization as default scheduling 

enum CUevent_wait_flags
    

Event wait flags 

######  Values 

CU_EVENT_WAIT_DEFAULT = 0x0
    Default event wait flag 
CU_EVENT_WAIT_EXTERNAL = 0x1
    When using stream capture, create an event wait node instead of the default behavior. This flag is invalid when used outside of capture. 

enum CUexecAffinityType
    

Execution Affinity Types 

######  Values 

CU_EXEC_AFFINITY_TYPE_SM_COUNT = 0
    Create a context with limited SMs. 
CU_EXEC_AFFINITY_TYPE_MAX
    

enum CUexternalMemoryHandleType
    

External memory handle types 

######  Values 

CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD = 1
    Handle is an opaque file descriptor 
CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32 = 2
    Handle is an opaque shared NT handle 
CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT = 3
    Handle is an opaque, globally shared handle 
CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP = 4
    Handle is a D3D12 heap object 
CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE = 5
    Handle is a D3D12 committed resource 
CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE = 6
    Handle is a shared NT handle to a D3D11 resource 
CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_RESOURCE_KMT = 7
    Handle is a globally shared handle to a D3D11 resource 
CU_EXTERNAL_MEMORY_HANDLE_TYPE_NVSCIBUF = 8
    Handle is an NvSciBuf object 
CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD = 9
    Handle is a dma_buf file descriptor 

enum CUexternalSemaphoreHandleType
    

External semaphore handle types 

######  Values 

CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD = 1
    Handle is an opaque file descriptor 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32 = 2
    Handle is an opaque shared NT handle 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT = 3
    Handle is an opaque, globally shared handle 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE = 4
    Handle is a shared NT handle referencing a D3D12 fence object 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_FENCE = 5
    Handle is a shared NT handle referencing a D3D11 fence object 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_NVSCISYNC = 6
    Opaque handle to NvSciSync Object 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_KEYED_MUTEX = 7
    Handle is a shared NT handle referencing a D3D11 keyed mutex object 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D11_KEYED_MUTEX_KMT = 8
    Handle is a globally shared handle referencing a D3D11 keyed mutex object 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD = 9
    Handle is an opaque file descriptor referencing a timeline semaphore 
CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32 = 10
    Handle is an opaque shared NT handle referencing a timeline semaphore 

enum CUfilter_mode
    

Texture reference filtering modes 

######  Values 

CU_TR_FILTER_MODE_POINT = 0
    Point filter mode 
CU_TR_FILTER_MODE_LINEAR = 1
    Linear filter mode 

enum CUflushGPUDirectRDMAWritesOptions
    

Bitmasks for [CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a33630698407acd57d625667eaa5014f6f)

######  Values 

CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_HOST = 1<<0
    [cuFlushGPUDirectRDMAWrites()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g265e3c82ef0f0fe035f85c4c45a8fbdf "Blocks until remote writes are visible to the specified scope.") and its CUDA Runtime API counterpart are supported on the device. 
CU_FLUSH_GPU_DIRECT_RDMA_WRITES_OPTION_MEMOPS = 1<<1
    The [CU_STREAM_WAIT_VALUE_FLUSH](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggf16864e8693d888f8178067470001b215dd93e7173619c943fae495568f4d771) flag and the [CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggb257b534afdb704b6ebdb99c16a5b292d4e126a89b57ebf4a213ee1774ed103f) MemOp are supported on the device. 

enum CUflushGPUDirectRDMAWritesScope
    

The scopes for [cuFlushGPUDirectRDMAWrites](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g265e3c82ef0f0fe035f85c4c45a8fbdf "Blocks until remote writes are visible to the specified scope.")

######  Values 

CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER = 100
    Blocks until remote writes are visible to the CUDA device context owning the data. 
CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_ALL_DEVICES = 200
    Blocks until remote writes are visible to all CUDA device contexts. 

enum CUflushGPUDirectRDMAWritesTarget
    

The targets for [cuFlushGPUDirectRDMAWrites](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g265e3c82ef0f0fe035f85c4c45a8fbdf "Blocks until remote writes are visible to the specified scope.")

######  Values 

CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX = 0
    Sets the target for [cuFlushGPUDirectRDMAWrites()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g265e3c82ef0f0fe035f85c4c45a8fbdf "Blocks until remote writes are visible to the specified scope.") to the currently active CUDA device context. 

enum CUfunc_cache
    

Function cache configurations 

######  Values 

CU_FUNC_CACHE_PREFER_NONE = 0x00
    no preference for shared memory or L1 (default) 
CU_FUNC_CACHE_PREFER_SHARED = 0x01
    prefer larger shared memory and smaller L1 cache 
CU_FUNC_CACHE_PREFER_L1 = 0x02
    prefer larger L1 cache and smaller shared memory 
CU_FUNC_CACHE_PREFER_EQUAL = 0x03
    prefer equal sized L1 cache and shared memory 

enum CUfunction_attribute
    

Function properties 

######  Values 

CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0
    The maximum number of threads per block, beyond which a launch of the function would fail. This number depends on both the function and the device on which the function is currently loaded. 
CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
    The size in bytes of statically-allocated shared memory required by this function. This does not include dynamically-allocated shared memory requested by the user at runtime. 
CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES = 2
    The size in bytes of user-allocated constant memory required by this function. 
CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
    The size in bytes of local memory used by each thread of this function. 
CU_FUNC_ATTRIBUTE_NUM_REGS = 4
    The number of registers used by each thread of this function. 
CU_FUNC_ATTRIBUTE_PTX_VERSION = 5
    The PTX virtual architecture version for which the function was compiled. This value is the major PTX version * 10 + the minor PTX version, so a PTX version 1.3 function would return the value 13. Note that this may return the undefined value of 0 for cubins compiled prior to CUDA 3.0. 
CU_FUNC_ATTRIBUTE_BINARY_VERSION = 6
    The binary architecture version for which the function was compiled. This value is the major binary version * 10 + the minor binary version, so a binary version 1.3 function would return the value 13. Note that this will return a value of 10 for legacy cubins that do not have a properly-encoded binary architecture version. 
CU_FUNC_ATTRIBUTE_CACHE_MODE_CA = 7
    The attribute to indicate whether the function has been compiled with user specified option "-Xptxas --dlcm=ca" set . 
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
    The maximum size in bytes of dynamically-allocated shared memory that can be used by this function. If the user-specified dynamic shared memory size is larger than this value, the launch will fail. The default value of this attribute is [CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a3708d91d4570063af37ee8e722d0cf32c) \- [CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg9d955dde0904a9b43ca4d875ac1551bc15651a634781263c9d4ee6070a3991f4), except when [CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg9d955dde0904a9b43ca4d875ac1551bc15651a634781263c9d4ee6070a3991f4) is greater than [CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a3708d91d4570063af37ee8e722d0cf32c), then the default value of this attribute is 0. The value can be increased to [CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a3e788564c0a95b866dc624fbc1b49dab3) \- [CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg9d955dde0904a9b43ca4d875ac1551bc15651a634781263c9d4ee6070a3991f4). See [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function."), [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
    On devices where the L1 cache and shared memory use the same hardware resources, this sets the shared memory carveout preference, in percent of the total shared memory. Refer to [CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a306a33c18889f6fc907412451c95154ed). This is only a hint, and the driver can choose a different ratio if required to execute the function. See [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function."), [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")
CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET = 10
    If this attribute is set, the kernel must launch with a valid cluster size specified. See [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function."), [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")
CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH = 11
    The required cluster width in blocks. The values must either all be 0 or all be positive. The validity of the cluster dimensions is otherwise checked at launch time.If the value is set during compile time, it cannot be set at runtime. Setting it at runtime will return CUDA_ERROR_NOT_PERMITTED. See [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function."), [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")
CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT = 12
    The required cluster height in blocks. The values must either all be 0 or all be positive. The validity of the cluster dimensions is otherwise checked at launch time.If the value is set during compile time, it cannot be set at runtime. Setting it at runtime should return CUDA_ERROR_NOT_PERMITTED. See [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function."), [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")
CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH = 13
    The required cluster depth in blocks. The values must either all be 0 or all be positive. The validity of the cluster dimensions is otherwise checked at launch time.If the value is set during compile time, it cannot be set at runtime. Setting it at runtime should return CUDA_ERROR_NOT_PERMITTED. See [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function."), [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")
CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14
    Whether the function can be launched with non-portable cluster size. 1 is allowed, 0 is disallowed. A non-portable cluster size may only function on the specific SKUs the program is tested on. The launch might fail if the program is run on a different hardware platform.CUDA API provides cudaOccupancyMaxActiveClusters to assist with checking whether the desired size can be launched on the current device.Portable Cluster SizeA portable cluster size is guaranteed to be functional on all compute capabilities higher than the target compute capability. The portable cluster size for sm_90 is 8 blocks per cluster. This value may increase for future compute capabilities.The specific hardware unit may support higher cluster sizes that’s not guaranteed to be portable. See [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function."), [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")
CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE = 15
    The block scheduling policy of a function. The value type is CUclusterSchedulingPolicy / cudaClusterSchedulingPolicy. See [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function."), [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")
CU_FUNC_ATTRIBUTE_DEVICE_NODE_UPDATE_SUPPORTED = 16
    Whether the function can be updated on device. 1 means device node update is supported, 0 is unsupported. See [cuFuncGetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g5e92a1b0d8d1b82cb00dcfb2de15961b "Returns information about a function."). 
CU_FUNC_ATTRIBUTE_MAX
    

enum CUgraphChildGraphNodeOwnership
    

Child graph node ownership 

######  Values 

CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE = 0
    Default behavior for a child graph node. Child graph is cloned into the parent and memory allocation/free nodes can't be present in the child graph. 
CU_GRAPH_CHILD_GRAPH_OWNERSHIP_MOVE = 1
    The child graph is moved to the parent. The handle to the child graph is owned by the parent and will be destroyed when the parent is destroyed.The following restrictions apply to child graphs after they have been moved: Cannot be independently instantiated or destroyed; Cannot be added as a child graph of a separate parent graph; Cannot be used as an argument to cuGraphExecUpdate; Cannot have additional memory allocation or free nodes added. 
CU_GRAPH_CHILD_GRAPH_OWNERSHIP_INVALID = -1
    Invalid ownership flag. Set when params are queried to prevent accidentally reusing the driver-owned graph object 

enum CUgraphConditionalNodeType
    

Conditional node types 

######  Values 

CU_GRAPH_COND_TYPE_IF = 0
    Conditional 'if/else' Node. Body[0] executed if condition is non-zero. If `size` == 2, an optional ELSE graph is created and this is executed if the condition is zero. 
CU_GRAPH_COND_TYPE_WHILE = 1
    Conditional 'while' Node. Body executed repeatedly while condition value is non-zero. 
CU_GRAPH_COND_TYPE_SWITCH = 2
    Conditional 'switch' Node. Body[n] is executed once, where 'n' is the value of the condition. If the condition does not match a body index, no body is launched. 

enum CUgraphDebugDot_flags
    

The additional write options for [cuGraphDebugDotPrint](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1g0fb0c4d319477a0a98da005fcb0dacc4 "Write a DOT file describing graph structure.")

######  Values 

CU_GRAPH_DEBUG_DOT_FLAGS_VERBOSE = 1<<0
    Output all debug data as if every debug flag is enabled 
CU_GRAPH_DEBUG_DOT_FLAGS_RUNTIME_TYPES = 1<<1
    Use CUDA Runtime structures for output 
CU_GRAPH_DEBUG_DOT_FLAGS_KERNEL_NODE_PARAMS = 1<<2
    Adds CUDA_KERNEL_NODE_PARAMS values to output 
CU_GRAPH_DEBUG_DOT_FLAGS_MEMCPY_NODE_PARAMS = 1<<3
    Adds CUDA_MEMCPY3D values to output 
CU_GRAPH_DEBUG_DOT_FLAGS_MEMSET_NODE_PARAMS = 1<<4
    Adds CUDA_MEMSET_NODE_PARAMS values to output 
CU_GRAPH_DEBUG_DOT_FLAGS_HOST_NODE_PARAMS = 1<<5
    Adds CUDA_HOST_NODE_PARAMS values to output 
CU_GRAPH_DEBUG_DOT_FLAGS_EVENT_NODE_PARAMS = 1<<6
    Adds CUevent handle from record and wait nodes to output 
CU_GRAPH_DEBUG_DOT_FLAGS_EXT_SEMAS_SIGNAL_NODE_PARAMS = 1<<7
    Adds CUDA_EXT_SEM_SIGNAL_NODE_PARAMS values to output 
CU_GRAPH_DEBUG_DOT_FLAGS_EXT_SEMAS_WAIT_NODE_PARAMS = 1<<8
    Adds CUDA_EXT_SEM_WAIT_NODE_PARAMS values to output 
CU_GRAPH_DEBUG_DOT_FLAGS_KERNEL_NODE_ATTRIBUTES = 1<<9
    Adds CUkernelNodeAttrValue values to output 
CU_GRAPH_DEBUG_DOT_FLAGS_HANDLES = 1<<10
    Adds node handles and every kernel function handle to output 
CU_GRAPH_DEBUG_DOT_FLAGS_MEM_ALLOC_NODE_PARAMS = 1<<11
    Adds memory alloc node parameters to output 
CU_GRAPH_DEBUG_DOT_FLAGS_MEM_FREE_NODE_PARAMS = 1<<12
    Adds memory free node parameters to output 
CU_GRAPH_DEBUG_DOT_FLAGS_BATCH_MEM_OP_NODE_PARAMS = 1<<13
    Adds batch mem op node parameters to output 
CU_GRAPH_DEBUG_DOT_FLAGS_EXTRA_TOPO_INFO = 1<<14
    Adds edge numbering information 
CU_GRAPH_DEBUG_DOT_FLAGS_CONDITIONAL_NODE_PARAMS = 1<<15
    Adds conditional node parameters to output 

enum CUgraphDependencyType
    

Type annotations that can be applied to graph edges as part of [CUgraphEdgeData](https://docs.nvidia.com/cuda/cuda-driver-api/structCUgraphEdgeData.html#structCUgraphEdgeData). 

######  Values 

CU_GRAPH_DEPENDENCY_TYPE_DEFAULT = 0
    This is an ordinary dependency. 
CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC = 1
    This dependency type allows the downstream node to use [`cudaGridDependencySynchronize()`](https://docs.nvidia.com/cuda/cuda-driver-api/cudaGridDependencySynchronize\(\)). It may only be used between kernel nodes, and must be used with either the [CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g888716de0c02411816a952c8426aef75) or [CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g2ed63d6106e76f6966b52c6a0814e789) outgoing port. 

enum CUgraphExecUpdateResult
    

CUDA Graph Update error types 

######  Values 

CU_GRAPH_EXEC_UPDATE_SUCCESS = 0x0
    The update succeeded 
CU_GRAPH_EXEC_UPDATE_ERROR = 0x1
    The update failed for an unexpected reason which is described in the return value of the function 
CU_GRAPH_EXEC_UPDATE_ERROR_TOPOLOGY_CHANGED = 0x2
    The update failed because the topology changed 
CU_GRAPH_EXEC_UPDATE_ERROR_NODE_TYPE_CHANGED = 0x3
    The update failed because a node type changed 
CU_GRAPH_EXEC_UPDATE_ERROR_FUNCTION_CHANGED = 0x4
    The update failed because the function of a kernel node changed (CUDA driver < 11.2) 
CU_GRAPH_EXEC_UPDATE_ERROR_PARAMETERS_CHANGED = 0x5
    The update failed because the parameters changed in a way that is not supported 
CU_GRAPH_EXEC_UPDATE_ERROR_NOT_SUPPORTED = 0x6
    The update failed because something about the node is not supported 
CU_GRAPH_EXEC_UPDATE_ERROR_UNSUPPORTED_FUNCTION_CHANGE = 0x7
    The update failed because the function of a kernel node changed in an unsupported way 
CU_GRAPH_EXEC_UPDATE_ERROR_ATTRIBUTES_CHANGED = 0x8
    The update failed because the node attributes changed in a way that is not supported 

enum CUgraphInstantiateResult
    

Graph instantiation results 

######  Values 

CUDA_GRAPH_INSTANTIATE_SUCCESS = 0
    Instantiation succeeded 
CUDA_GRAPH_INSTANTIATE_ERROR = 1
    Instantiation failed for an unexpected reason which is described in the return value of the function 
CUDA_GRAPH_INSTANTIATE_INVALID_STRUCTURE = 2
    Instantiation failed due to invalid structure, such as cycles 
CUDA_GRAPH_INSTANTIATE_NODE_OPERATION_NOT_SUPPORTED = 3
    Instantiation for device launch failed because the graph contained an unsupported operation 
CUDA_GRAPH_INSTANTIATE_MULTIPLE_CTXS_NOT_SUPPORTED = 4
    Instantiation for device launch failed due to the nodes belonging to different contexts 
CUDA_GRAPH_INSTANTIATE_CONDITIONAL_HANDLE_UNUSED = 5
    One or more conditional handles are not associated with conditional nodes 

enum CUgraphInstantiate_flags
    

Flags for instantiating a graph 

######  Values 

CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH = 1
    Automatically free memory allocated in a graph before relaunching. 
CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD = 2
    Automatically upload the graph after instantiation. Only supported by [cuGraphInstantiateWithParams](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1g8d9541e4df43ee8440e794634a0d1af8 "Creates an executable graph from a graph."). The upload will be performed using the stream provided in `instantiateParams`. 
CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH = 4
    Instantiate the graph to be launchable from the device. This flag can only be used on platforms which support unified addressing. This flag cannot be used in conjunction with CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH. 
CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY = 8
    Run the graph using the per-node priority attributes rather than the priority of the stream it is launched into. 

enum CUgraphNodeType
    

Graph node types 

######  Values 

CU_GRAPH_NODE_TYPE_KERNEL = 0
    GPU kernel node 
CU_GRAPH_NODE_TYPE_MEMCPY = 1
    Memcpy node 
CU_GRAPH_NODE_TYPE_MEMSET = 2
    Memset node 
CU_GRAPH_NODE_TYPE_HOST = 3
    Host (executable) node 
CU_GRAPH_NODE_TYPE_GRAPH = 4
    Node which executes an embedded graph 
CU_GRAPH_NODE_TYPE_EMPTY = 5
    Empty (no-op) node 
CU_GRAPH_NODE_TYPE_WAIT_EVENT = 6
    External event wait node 
CU_GRAPH_NODE_TYPE_EVENT_RECORD = 7
    External event record node 
CU_GRAPH_NODE_TYPE_EXT_SEMAS_SIGNAL = 8
    External semaphore signal node 
CU_GRAPH_NODE_TYPE_EXT_SEMAS_WAIT = 9
    External semaphore wait node 
CU_GRAPH_NODE_TYPE_MEM_ALLOC = 10
    Memory Allocation Node 
CU_GRAPH_NODE_TYPE_MEM_FREE = 11
    Memory Free Node 
CU_GRAPH_NODE_TYPE_BATCH_MEM_OP = 12
    Batch MemOp Node See [cuStreamBatchMemOp](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g764c442de9b671f9dec856e8ae531ed1 "Batch operations to synchronize the stream via memory operations.") and [CUstreamBatchMemOpType](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gb257b534afdb704b6ebdb99c16a5b292) for what these nodes can do. 
CU_GRAPH_NODE_TYPE_CONDITIONAL = 13
    Conditional NodeMay be used to implement a conditional execution path or loop inside of a graph. The graph(s) contained within the body of the conditional node can be selectively executed or iterated upon based on the value of a conditional variable.Handles must be created in advance of creating the node using [cuGraphConditionalHandleCreate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1gece6f3b9e85d0edb8484d625fe567376 "Create a conditional handle.").The following restrictions apply to graphs which contain conditional nodes: The graph cannot be used in a child node. Only one instantiation of the graph may exist at any point in time. The graph cannot be cloned.To set the control value, supply a default value when creating the handle and/or call [cudaGraphSetConditional](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html#group__CUDART__GRAPH_1gde392fa316b963233219ab3caac9f1b3) from device code. 
CU_GRAPH_NODE_TYPE_RESERVED_16 = 16
    Reserved 

enum CUgraphicsMapResourceFlags
    

Flags for mapping and unmapping interop resources 

######  Values 

CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE = 0x00
    
CU_GRAPHICS_MAP_RESOURCE_FLAGS_READ_ONLY = 0x01
    
CU_GRAPHICS_MAP_RESOURCE_FLAGS_WRITE_DISCARD = 0x02
    

enum CUgraphicsRegisterFlags
    

Flags to register a graphics resource 

######  Values 

CU_GRAPHICS_REGISTER_FLAGS_NONE = 0x00
    
CU_GRAPHICS_REGISTER_FLAGS_READ_ONLY = 0x01
    
CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD = 0x02
    
CU_GRAPHICS_REGISTER_FLAGS_SURFACE_LDST = 0x04
    
CU_GRAPHICS_REGISTER_FLAGS_TEXTURE_GATHER = 0x08
    

enum CUipcMem_flags
    

CUDA Ipc Mem Flags 

######  Values 

CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1
    Automatically enable peer access between remote devices as needed 

enum CUjitInputType
    

Device code formats 

######  Values 

CU_JIT_INPUT_CUBIN = 0
    Compiled device-class-specific device code Applicable options: none 
CU_JIT_INPUT_PTX = 1
    PTX source code Applicable options: PTX compiler options 
CU_JIT_INPUT_FATBINARY = 2
    Bundle of multiple cubins and/or PTX of some device code Applicable options: PTX compiler options, [CU_JIT_FALLBACK_STRATEGY](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d23623ac0db90309333207d6c37701602)
CU_JIT_INPUT_OBJECT = 3
    Host object with embedded device code Applicable options: PTX compiler options, [CU_JIT_FALLBACK_STRATEGY](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d23623ac0db90309333207d6c37701602)
CU_JIT_INPUT_LIBRARY = 4
    Archive of host objects with embedded device code Applicable options: PTX compiler options, [CU_JIT_FALLBACK_STRATEGY](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d23623ac0db90309333207d6c37701602)
CU_JIT_INPUT_NVVM = 5
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000064)

High-level intermediate code for link-time optimization Applicable options: NVVM compiler options, PTX compiler options

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_NUM_INPUT_TYPES = 6
    

enum CUjit_cacheMode
    

Caching modes for dlcm 

######  Values 

CU_JIT_CACHE_OPTION_NONE = 0
    Compile with no -dlcm flag specified 
CU_JIT_CACHE_OPTION_CG
    Compile with L1 cache disabled 
CU_JIT_CACHE_OPTION_CA
    Compile with L1 cache enabled 

enum CUjit_fallback
    

Cubin matching fallback strategies 

######  Values 

CU_PREFER_PTX = 0
    Prefer to compile ptx if exact binary match not found 
CU_PREFER_BINARY
    Prefer to fall back to compatible binary code if exact match not found 

enum CUjit_option
    

Online compiler and linker options 

######  Values 

CU_JIT_MAX_REGISTERS = 0
    Max number of registers that a thread may use. Option type: unsigned int Applies to: compiler only 
CU_JIT_THREADS_PER_BLOCK = 1
    IN: Specifies minimum number of threads per block to target compilation for OUT: Returns the number of threads the compiler actually targeted. This restricts the resource utilization of the compiler (e.g. max registers) such that a block with the given number of threads should be able to launch based on register limitations. Note, this option does not currently take into account any other resource limitations, such as shared memory utilization. Cannot be combined with [CU_JIT_TARGET](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d3bf12ddeaa2a9d64db4d20de537cd596). Option type: unsigned int Applies to: compiler only 
CU_JIT_WALL_TIME = 2
    Overwrites the option value with the total wall clock time, in milliseconds, spent in the compiler and linker Option type: float Applies to: compiler and linker 
CU_JIT_INFO_LOG_BUFFER = 3
    Pointer to a buffer in which to print any log messages that are informational in nature (the buffer size is specified via option [CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d8dc284de594cc1504db521869ad47cd9)) Option type: char * Applies to: compiler and linker 
CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4
    IN: Log buffer size in bytes. Log messages will be capped at this size (including null terminator) OUT: Amount of log buffer filled with messages Option type: unsigned int Applies to: compiler and linker 
CU_JIT_ERROR_LOG_BUFFER = 5
    Pointer to a buffer in which to print any log messages that reflect errors (the buffer size is specified via option [CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d4e5c6eb78ba970a0b1683ac040044811)) Option type: char * Applies to: compiler and linker 
CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
    IN: Log buffer size in bytes. Log messages will be capped at this size (including null terminator) OUT: Amount of log buffer filled with messages Option type: unsigned int Applies to: compiler and linker 
CU_JIT_OPTIMIZATION_LEVEL = 7
    Level of optimizations to apply to generated code (0 - 4), with 4 being the default and highest level of optimizations. Option type: unsigned int Applies to: compiler only 
CU_JIT_TARGET_FROM_CUCONTEXT = 8
    No option value required. Determines the target based on the current attached context (default) Option type: No option value needed Applies to: compiler and linker 
CU_JIT_TARGET = 9
    Target is chosen based on supplied [CUjit_target](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ge443308cb7ed1d52b85b487305779184). Cannot be combined with [CU_JIT_THREADS_PER_BLOCK](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997de2d4d9ff4fbd21f21039f182616ba1fc). Option type: unsigned int for enumerated type [CUjit_target](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ge443308cb7ed1d52b85b487305779184) Applies to: compiler and linker 
CU_JIT_FALLBACK_STRATEGY = 10
    Specifies choice of fallback strategy if matching cubin is not found. Choice is based on supplied [CUjit_fallback](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g4a1a92ea65e18b06907b981848c282f2). This option cannot be used with cuLink* APIs as the linker requires exact matches. Option type: unsigned int for enumerated type [CUjit_fallback](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g4a1a92ea65e18b06907b981848c282f2) Applies to: compiler only 
CU_JIT_GENERATE_DEBUG_INFO = 11
    Specifies whether to create debug information in output (-g) (0: false, default) Option type: int Applies to: compiler and linker 
CU_JIT_LOG_VERBOSE = 12
    Generate verbose log messages (0: false, default) Option type: int Applies to: compiler and linker 
CU_JIT_GENERATE_LINE_INFO = 13
    Generate line number information (-lineinfo) (0: false, default) Option type: int Applies to: compiler only 
CU_JIT_CACHE_MODE = 14
    Specifies whether to enable caching explicitly (-dlcm) Choice is based on supplied CUjit_cacheMode_enum. Option type: unsigned int for enumerated type CUjit_cacheMode_enum Applies to: compiler only 
CU_JIT_NEW_SM3X_OPT = 15
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000053)

This jit option is deprecated and should not be used. 

CU_JIT_FAST_COMPILE = 16
    This jit option is used for internal purpose only. 
CU_JIT_GLOBAL_SYMBOL_NAMES = 17
    Array of device symbol names that will be relocated to the corresponding host addresses stored in [CU_JIT_GLOBAL_SYMBOL_ADDRESSES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d9ed137c8a50c7fac811ef7a63c5ae74f). Must contain [CU_JIT_GLOBAL_SYMBOL_COUNT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997dd6274c174e780689d0eeddd0a9ce1073) entries. When loading a device module, driver will relocate all encountered unresolved symbols to the host addresses. It is only allowed to register symbols that correspond to unresolved global variables. It is illegal to register the same device symbol at multiple addresses. Option type: const char ** Applies to: dynamic linker only 
CU_JIT_GLOBAL_SYMBOL_ADDRESSES = 18
    Array of host addresses that will be used to relocate corresponding device symbols stored in [CU_JIT_GLOBAL_SYMBOL_NAMES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997da4942ac1cbfb5b2a43994e2acfe3cce0). Must contain [CU_JIT_GLOBAL_SYMBOL_COUNT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997dd6274c174e780689d0eeddd0a9ce1073) entries. Option type: void ** Applies to: dynamic linker only 
CU_JIT_GLOBAL_SYMBOL_COUNT = 19
    Number of entries in [CU_JIT_GLOBAL_SYMBOL_NAMES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997da4942ac1cbfb5b2a43994e2acfe3cce0) and [CU_JIT_GLOBAL_SYMBOL_ADDRESSES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d9ed137c8a50c7fac811ef7a63c5ae74f) arrays. Option type: unsigned int Applies to: dynamic linker only 
CU_JIT_LTO = 20
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000054)

Enable link-time optimization (-dlto) for device code (Disabled by default). This option is not supported on 32-bit platforms. Option type: int Applies to: compiler and linker

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_FTZ = 21
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000055)

Control single-precision denormals (-ftz) support (0: false, default). 1 : flushes denormal values to zero 0 : preserves denormal values Option type: int Applies to: link-time optimization specified with CU_JIT_LTO

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_PREC_DIV = 22
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000056)

Control single-precision floating-point division and reciprocals (-prec-div) support (1: true, default). 1 : Enables the IEEE round-to-nearest mode 0 : Enables the fast approximation mode Option type: int Applies to: link-time optimization specified with CU_JIT_LTO

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_PREC_SQRT = 23
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000057)

Control single-precision floating-point square root (-prec-sqrt) support (1: true, default). 1 : Enables the IEEE round-to-nearest mode 0 : Enables the fast approximation mode Option type: int Applies to: link-time optimization specified with CU_JIT_LTO

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_FMA = 24
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000058)

Enable/Disable the contraction of floating-point multiplies and adds/subtracts into floating-point multiply-add (-fma) operations (1: Enable, default; 0: Disable). Option type: int Applies to: link-time optimization specified with CU_JIT_LTO

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_REFERENCED_KERNEL_NAMES = 25
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000059)

Array of kernel names that should be preserved at link time while others can be removed. Must contain [CU_JIT_REFERENCED_KERNEL_COUNT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d70d0672317491b398f27bac394b9f66d) entries. Note that kernel names can be mangled by the compiler in which case the mangled name needs to be specified. Wildcard "*" can be used to represent zero or more characters instead of specifying the full or mangled name. It is important to note that the wildcard "*" is also added implicitly. For example, specifying "foo" will match "foobaz", "barfoo", "barfoobaz" and thus preserve all kernels with those names. This can be avoided by providing a more specific name like "barfoobaz". Option type: const char ** Applies to: dynamic linker only

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_REFERENCED_KERNEL_COUNT = 26
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000060)

Number of entries in [CU_JIT_REFERENCED_KERNEL_NAMES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997dcccfb079541213dc65880ade3de8e2d5) array. Option type: unsigned int Applies to: dynamic linker only

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_REFERENCED_VARIABLE_NAMES = 27
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000061)

Array of variable names (__device__ and/or __constant__) that should be preserved at link time while others can be removed. Must contain [CU_JIT_REFERENCED_VARIABLE_COUNT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997dca302462528cbe24cb45574450033a0b) entries. Note that variable names can be mangled by the compiler in which case the mangled name needs to be specified. Wildcard "*" can be used to represent zero or more characters instead of specifying the full or mangled name. It is important to note that the wildcard "*" is also added implicitly. For example, specifying "foo" will match "foobaz", "barfoo", "barfoobaz" and thus preserve all variables with those names. This can be avoided by providing a more specific name like "barfoobaz". Option type: const char ** Applies to: link-time optimization specified with CU_JIT_LTO

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_REFERENCED_VARIABLE_COUNT = 28
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000062)

Number of entries in [CU_JIT_REFERENCED_VARIABLE_NAMES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997de3b8c7b5417b4c1719a56ecfbed28d08) array. Option type: unsigned int Applies to: link-time optimization specified with CU_JIT_LTO

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_OPTIMIZE_UNUSED_DEVICE_VARIABLES = 29
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000063)

This option serves as a hint to enable the JIT compiler/linker to remove constant (__constant__) and device (__device__) variables unreferenced in device code (Disabled by default). Note that host references to constant and device variables using APIs like [cuModuleGetGlobal()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html#group__CUDA__MODULE_1gf3e43672e26073b1081476dbf47a86ab "Returns a global pointer from a module.") with this option specified may result in undefined behavior unless the variables are explicitly specified using [CU_JIT_REFERENCED_VARIABLE_NAMES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997de3b8c7b5417b4c1719a56ecfbed28d08). Option type: int Applies to: link-time optimization specified with CU_JIT_LTO

Only valid with LTO-IR compiled with toolkits prior to CUDA 12.0 

CU_JIT_POSITION_INDEPENDENT_CODE = 30
    Generate position independent code (0: false) Option type: int Applies to: compiler only 
CU_JIT_MIN_CTA_PER_SM = 31
    This option hints to the JIT compiler the minimum number of CTAs from the kernel’s grid to be mapped to a SM. This option is ignored when used together with [CU_JIT_MAX_REGISTERS](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d09d22b367aad5ca99cca6fe95043896b) or [CU_JIT_THREADS_PER_BLOCK](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997de2d4d9ff4fbd21f21039f182616ba1fc). Optimizations based on this option need [CU_JIT_MAX_THREADS_PER_BLOCK](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d8685acb8251abf7b9bed80ff58fd29ca) to be specified as well. For kernels already using PTX directive .minnctapersm, this option will be ignored by default. Use [CU_JIT_OVERRIDE_DIRECTIVE_VALUES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d504fc22695a386ac14ee66250bbc3a2d) to let this option take precedence over the PTX directive. Option type: unsigned int Applies to: compiler only 
CU_JIT_MAX_THREADS_PER_BLOCK = 32
    Maximum number threads in a thread block, computed as the product of the maximum extent specifed for each dimension of the block. This limit is guaranteed not to be exeeded in any invocation of the kernel. Exceeding the the maximum number of threads results in runtime error or kernel launch failure. For kernels already using PTX directive .maxntid, this option will be ignored by default. Use [CU_JIT_OVERRIDE_DIRECTIVE_VALUES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d504fc22695a386ac14ee66250bbc3a2d) to let this option take precedence over the PTX directive. Option type: int Applies to: compiler only 
CU_JIT_OVERRIDE_DIRECTIVE_VALUES = 33
    This option lets the values specified using [CU_JIT_MAX_REGISTERS](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d09d22b367aad5ca99cca6fe95043896b), [CU_JIT_THREADS_PER_BLOCK](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997de2d4d9ff4fbd21f21039f182616ba1fc), [CU_JIT_MAX_THREADS_PER_BLOCK](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997d8685acb8251abf7b9bed80ff58fd29ca) and [CU_JIT_MIN_CTA_PER_SM](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5527fa8030d5cabedc781a04dbd1997db921437bcce82ccac4b4adcdd9310bd6) take precedence over any PTX directives. (0: Disable, default; 1: Enable) Option type: int Applies to: compiler only 
CU_JIT_SPLIT_COMPILE = 34
    This option specifies the maximum number of concurrent threads to use when running compiler optimizations. If the specified value is 1, the option will be ignored. If the specified value is 0, the number of threads will match the number of CPUs on the underlying machine. Otherwise, if the option is N, then up to N threads will be used. Option type: unsigned int Applies to: compiler only 
CU_JIT_BINARY_LOADER_THREAD_COUNT = 35
    This option specifies the maximum number of concurrent threads to use when compiling device code. If the specified value is 1, the option will be ignored. If the specified value is 0, the number of threads will match the number of CPUs on the underlying machine. Otherwise, if the option is N, then up to N threads will be used. This option is ignored if the env var CUDA_BINARY_LOADER_THREAD_COUNT is set. Option type: unsigned int Applies to: compiler and linker 
CU_JIT_NUM_OPTIONS
    

enum CUjit_target
    

Online compilation targets 

######  Values 

CU_TARGET_COMPUTE_30 = 30
    Compute device class 3.0 
CU_TARGET_COMPUTE_32 = 32
    Compute device class 3.2 
CU_TARGET_COMPUTE_35 = 35
    Compute device class 3.5 
CU_TARGET_COMPUTE_37 = 37
    Compute device class 3.7 
CU_TARGET_COMPUTE_50 = 50
    Compute device class 5.0 
CU_TARGET_COMPUTE_52 = 52
    Compute device class 5.2 
CU_TARGET_COMPUTE_53 = 53
    Compute device class 5.3 
CU_TARGET_COMPUTE_60 = 60
    Compute device class 6.0. 
CU_TARGET_COMPUTE_61 = 61
    Compute device class 6.1. 
CU_TARGET_COMPUTE_62 = 62
    Compute device class 6.2. 
CU_TARGET_COMPUTE_70 = 70
    Compute device class 7.0. 
CU_TARGET_COMPUTE_72 = 72
    Compute device class 7.2. 
CU_TARGET_COMPUTE_75 = 75
    Compute device class 7.5. 
CU_TARGET_COMPUTE_80 = 80
    Compute device class 8.0. 
CU_TARGET_COMPUTE_86 = 86
    Compute device class 8.6. 
CU_TARGET_COMPUTE_87 = 87
    Compute device class 8.7. 
CU_TARGET_COMPUTE_89 = 89
    Compute device class 8.9. 
CU_TARGET_COMPUTE_90 = 90
    Compute device class 9.0. 
CU_TARGET_COMPUTE_100 = 100
    Compute device class 10.0. 
CU_TARGET_COMPUTE_110 = 110
    Compute device class 11.0. 
CU_TARGET_COMPUTE_103 = 103
    Compute device class 10.3. 
CU_TARGET_COMPUTE_120 = 120
    Compute device class 12.0. 
CU_TARGET_COMPUTE_121 = 121
    Compute device class 12.1. Compute device class 9.0. with accelerated features. 
CU_TARGET_COMPUTE_90A = CU_COMPUTE_ACCELERATED_TARGET_BASE+CU_TARGET_COMPUTE_90
    Compute device class 10.0. with accelerated features. 
CU_TARGET_COMPUTE_100A = CU_COMPUTE_ACCELERATED_TARGET_BASE+CU_TARGET_COMPUTE_100
    Compute device class 11.0 with accelerated features. 
CU_TARGET_COMPUTE_110A = CU_COMPUTE_ACCELERATED_TARGET_BASE+CU_TARGET_COMPUTE_110
    Compute device class 10.3. with accelerated features. 
CU_TARGET_COMPUTE_103A = CU_COMPUTE_ACCELERATED_TARGET_BASE+CU_TARGET_COMPUTE_103
    Compute device class 12.0. with accelerated features. 
CU_TARGET_COMPUTE_120A = CU_COMPUTE_ACCELERATED_TARGET_BASE+CU_TARGET_COMPUTE_120
    Compute device class 12.1. with accelerated features. 
CU_TARGET_COMPUTE_121A = CU_COMPUTE_ACCELERATED_TARGET_BASE+CU_TARGET_COMPUTE_121
    Compute device class 10.x with family features. 
CU_TARGET_COMPUTE_100F = CU_COMPUTE_FAMILY_TARGET_BASE+CU_TARGET_COMPUTE_100
    Compute device class 11.0 with family features. 
CU_TARGET_COMPUTE_110F = CU_COMPUTE_FAMILY_TARGET_BASE+CU_TARGET_COMPUTE_110
    Compute device class 10.3. with family features. 
CU_TARGET_COMPUTE_103F = CU_COMPUTE_FAMILY_TARGET_BASE+CU_TARGET_COMPUTE_103
    Compute device class 12.0. with family features. 
CU_TARGET_COMPUTE_120F = CU_COMPUTE_FAMILY_TARGET_BASE+CU_TARGET_COMPUTE_120
    Compute device class 12.1. with family features. 
CU_TARGET_COMPUTE_121F = CU_COMPUTE_FAMILY_TARGET_BASE+CU_TARGET_COMPUTE_121
    

enum CUlaunchAttributeID
    

Launch attributes enum; used as id field of [CUlaunchAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchAttribute.html#structCUlaunchAttribute)

######  Values 

CU_LAUNCH_ATTRIBUTE_IGNORE = 0
    Ignored entry, for convenient composition 
CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
    Valid for streams, graph nodes, launches. See [CUlaunchAttributeValue::accessPolicyWindow](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_1154aa6110d2610fb68ec60bc9337073b). 
CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 2
    Valid for graph nodes, launches. See [CUlaunchAttributeValue::cooperative](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_13015f3dc785dce3a2c250b852457082a). 
CU_LAUNCH_ATTRIBUTE_SYNCHRONIZATION_POLICY = 3
    Valid for streams. See [CUlaunchAttributeValue::syncPolicy](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_1bfc7b2566d09fbd679636513d5c07cd8). 
CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
    Valid for graph nodes, launches. See [CUlaunchAttributeValue::clusterDim](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_171f9182ab9f932025a038def93ce1a94). 
CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE = 5
    Valid for graph nodes, launches. See [CUlaunchAttributeValue::clusterSchedulingPolicyPreference](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_1714fd4571d6ef99a53a20d378eebb2ba). 
CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
    Valid for launches. Setting [CUlaunchAttributeValue::programmaticStreamSerializationAllowed](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_121590ca9c3de21690d12d9c7f73917ab) to non-0 signals that the kernel will use programmatic means to resolve its stream dependency, so that the CUDA runtime should opportunistically allow the grid's execution to overlap with the previous kernel in the stream, if that kernel requests the overlap. The dependent launches can choose to wait on the dependency using the programmatic sync ([cudaGridDependencySynchronize()](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html#group__CUDART__EXECUTION_1g9057f99234a8311c4c5d426cd501d99d) or equivalent PTX instructions). 
CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT = 7
    Valid for launches. Set [CUlaunchAttributeValue::programmaticEvent](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_149992756050c46d440486034949a2c0c) to record the event. Event recorded through this launch attribute is guaranteed to only trigger after all block in the associated kernel trigger the event. A block can trigger the event through PTX launchdep.release or CUDA builtin function [cudaTriggerProgrammaticLaunchCompletion()](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html#group__CUDART__EXECUTION_1ge194af462d927583bed3acf60d450218). A trigger can also be inserted at the beginning of each block's execution if triggerAtBlockStart is set to non-0. The dependent launches can choose to wait on the dependency using the programmatic sync ([cudaGridDependencySynchronize()](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html#group__CUDART__EXECUTION_1g9057f99234a8311c4c5d426cd501d99d) or equivalent PTX instructions). Note that dependents (including the CPU thread calling [cuEventSynchronize()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html#group__CUDA__EVENT_1g9e520d34e51af7f5375610bca4add99c "Waits for an event to complete.")) are not guaranteed to observe the release precisely when it is released. For example, [cuEventSynchronize()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html#group__CUDA__EVENT_1g9e520d34e51af7f5375610bca4add99c "Waits for an event to complete.") may only observe the event trigger long after the associated kernel has completed. This recording type is primarily meant for establishing programmatic dependency between device tasks. Note also this type of dependency allows, but does not guarantee, concurrent execution of tasks. The event supplied must not be an interprocess or interop event. The event must disable timing (i.e. must be created with the [CU_EVENT_DISABLE_TIMING](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5ae04079c671c8e659a3a27c7b23f629daa5463f64794c10b78c603d23c0bff2) flag set). 
CU_LAUNCH_ATTRIBUTE_PRIORITY = 8
    Valid for streams, graph nodes, launches. See [CUlaunchAttributeValue::priority](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_18b3a370124a50866fcdb1c9cb5580e96). 
CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN_MAP = 9
    Valid for streams, graph nodes, launches. See [CUlaunchAttributeValue::memSyncDomainMap](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_134552cdc66a0a5373d8515108d9c63d6). 
CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN = 10
    Valid for streams, graph nodes, launches. See [CUlaunchAttributeValue::memSyncDomain](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_168b8301d88ce5c6e69fc5f08734e55a8). 
CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION = 11
    Valid for graph nodes, launches. Set [CUlaunchAttributeValue::preferredClusterDim](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_12e4405d769d2302fd8d0f9b7764f3cb3) to allow the kernel launch to specify a preferred substitute cluster dimension. Blocks may be grouped according to either the dimensions specified with this attribute (grouped into a "preferred substitute cluster"), or the one specified with [CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg6f6565b334be6bb3134868e10bbdd331f1a227eb6283f2a292cf5a38cdceb638) attribute (grouped into a "regular cluster"). The cluster dimensions of a "preferred substitute cluster" shall be an integer multiple greater than zero of the regular cluster dimensions. The device will attempt - on a best-effort basis - to group thread blocks into preferred clusters over grouping them into regular clusters. When it deems necessary (primarily when the device temporarily runs out of physical resources to launch the larger preferred clusters), the device may switch to launch the regular clusters instead to attempt to utilize as much of the physical device resources as possible. Each type of cluster will have its enumeration / coordinate setup as if the grid consists solely of its type of cluster. For example, if the preferred substitute cluster dimensions double the regular cluster dimensions, there might be simultaneously a regular cluster indexed at (1,0,0), and a preferred cluster indexed at (1,0,0). In this example, the preferred substitute cluster (1,0,0) replaces regular clusters (2,0,0) and (3,0,0) and groups their blocks. This attribute will only take effect when a regular cluster dimension has been specified. The preferred substitute cluster dimension must be an integer multiple greater than zero of the regular cluster dimension and must divide the grid. It must also be no more than `maxBlocksPerCluster`, if it is set in the kernel's `__launch_bounds__`. Otherwise it must be less than the maximum value the driver can support. Otherwise, setting this attribute to a value physically unable to fit on any particular device is permitted. 
CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT = 12
    Valid for launches. Set [CUlaunchAttributeValue::launchCompletionEvent](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_1af92a022a05eba8d91f8c6b39c8d3db2) to record the event. Nominally, the event is triggered once all blocks of the kernel have begun execution. Currently this is a best effort. If a kernel B has a launch completion dependency on a kernel A, B may wait until A is complete. Alternatively, blocks of B may begin before all blocks of A have begun, for example if B can claim execution resources unavailable to A (e.g. they run on different GPUs) or if B is a higher priority than A. Exercise caution if such an ordering inversion could lead to deadlock. A launch completion event is nominally similar to a programmatic event with `triggerAtBlockStart` set except that it is not visible to [`cudaGridDependencySynchronize()`](https://docs.nvidia.com/cuda/cuda-driver-api/cudaGridDependencySynchronize\(\)) and can be used with compute capability less than 9.0. The event supplied must not be an interprocess or interop event. The event must disable timing (i.e. must be created with the [CU_EVENT_DISABLE_TIMING](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg5ae04079c671c8e659a3a27c7b23f629daa5463f64794c10b78c603d23c0bff2) flag set). 
CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE = 13
    Valid for graph nodes, launches. This attribute is graphs-only, and passing it to a launch in a non-capturing stream will result in an error. CUlaunchAttributeValue::deviceUpdatableKernelNode::deviceUpdatable can only be set to 0 or 1. Setting the field to 1 indicates that the corresponding kernel node should be device-updatable. On success, a handle will be returned via CUlaunchAttributeValue::deviceUpdatableKernelNode::devNode which can be passed to the various device-side update functions to update the node's kernel parameters from within another kernel. For more information on the types of device updates that can be made, as well as the relevant limitations thereof, see [cudaGraphKernelNodeUpdatesApply](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html#group__CUDART__GRAPH_1g2d558cf37c9616365c67447e61ac0d6a). Nodes which are device-updatable have additional restrictions compared to regular kernel nodes. Firstly, device-updatable nodes cannot be removed from their graph via [cuGraphDestroyNode](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1g00ed16434d983d8f0011683eacaf19b9 "Remove a node from the graph."). Additionally, once opted-in to this functionality, a node cannot opt out, and any attempt to set the deviceUpdatable attribute to 0 will result in an error. Device-updatable kernel nodes also cannot have their attributes copied to/from another kernel node via [cuGraphKernelNodeCopyAttributes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1ga5f4e6786704bf710b61a26146c51c9e "Copies attributes from source node to destination node."). Graphs containing one or more device-updatable nodes also do not allow multiple instantiation, and neither the graph nor its instantiated version can be passed to [cuGraphExecUpdate](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1g96efefc56df46927da7297f122adfb9f "Check whether an executable graph can be updated with a graph and perform the update if possible."). If a graph contains device-updatable nodes and updates those nodes from the device from within the graph, the graph must be uploaded with [cuGraphUpload](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1ga7eb9849e6e4604864a482b38f25be48 "Uploads an executable graph in a stream.") before it is launched. For such a graph, if host-side executable graph updates are made to the device-updatable nodes, the graph must be uploaded before it is launched again. 
CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 14
    Valid for launches. On devices where the L1 cache and shared memory use the same hardware resources, setting [CUlaunchAttributeValue::sharedMemCarveout](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_1b4890866538ded7d27e648d399caaff2) to a percentage between 0-100 signals the CUDA driver to set the shared memory carveout preference, in percent of the total shared memory for that kernel launch. This attribute takes precedence over [CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg9d955dde0904a9b43ca4d875ac1551bcc75f6fd470b848653f026b8c82c10ae3). This is only a hint, and the CUDA driver can choose a different configuration if required for the launch. 
CU_LAUNCH_ATTRIBUTE_NVLINK_UTIL_CENTRIC_SCHEDULING = 16
    Valid for streams, graph nodes, launches. This attribute is a hint to the CUDA runtime that the launch should attempt to make the kernel maximize its NVLINK utilization. When possible to honor this hint, CUDA will assume each block in the grid launch will carry out an even amount of NVLINK traffic, and make a best-effort attempt to adjust the kernel launch based on that assumption. This attribute is a hint only. CUDA makes no functional or performance guarantee. Its applicability can be affected by many different factors, including driver version (i.e. CUDA doesn't guarantee the performance characteristics will be maintained between driver versions or a driver update could alter or regress previously observed perf characteristics.) It also doesn't guarantee a successful result, i.e. applying the attribute may not improve the performance of either the targeted kernel or the encapsulating application. Valid values for CUlaunchAttributeValue::nvlinkUtilCentricScheduling are 0 (disabled) and 1 (enabled). 
CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE = 17
    Valid for graph nodes, launches. This controls whether the kernel launch is allowed to use a non-portable cluster size. Valid values for [CUlaunchAttributeValue::portableClusterSizeMode](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUlaunchAttributeValue.html#unionCUlaunchAttributeValue_1b59ceb6906a7de4ce07de5f2269d18b3) are described in [CUlaunchAttributePortableClusterMode](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1geb6323dd92d20fdf48e4cf68122e77a1). Any other value will return [CUDA_ERROR_INVALID_VALUE](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggc6c391505e117393cc2558fff6bfc2e990696c86fcee1f536a1ec7d25867feeb)
CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE = 18
    Valid for graph nodes, launches. This indicates if the kernel is allowed to use a non-portable dynamic shared memory mode. 

enum CUlaunchAttributePortableClusterMode
    

Enum for defining applicability of portable cluster size, used with [cuLaunchKernelEx](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1gb9c891eb6bb8f4089758e64c9c976db9 "Launches a CUDA function CUfunction or a CUDA kernel CUkernel with launch-time configuration.")

######  Values 

CU_LAUNCH_PORTABLE_CLUSTER_MODE_DEFAULT = 0
    The default to use for allowing non-portable cluster size on launch - uses current function attribute for [CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg9d955dde0904a9b43ca4d875ac1551bce5ea0cdab1af87e68ac45e19e4c52c5d)
CU_LAUNCH_PORTABLE_CLUSTER_MODE_REQUIRE_PORTABLE = 1
    Specifies that the cluster size requested must be a portable size 
CU_LAUNCH_PORTABLE_CLUSTER_MODE_ALLOW_NON_PORTABLE = 2
    Specifies that the cluster size requested may be a non-portable size 

enum CUlaunchMemSyncDomain
    

Memory Synchronization Domain

A kernel can be launched in a specified memory synchronization domain that affects all memory operations issued by that kernel. A memory barrier issued in one domain will only order memory operations in that domain, thus eliminating latency increase from memory barriers ordering unrelated traffic. 

By default, kernels are launched in domain 0. Kernel launched with [CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg471f645fa24df354626fe8107358e05fd06c15e0689a9ec3b9393a32646f5417) will have a different domain ID. User may also alter the domain ID with [CUlaunchMemSyncDomainMap](https://docs.nvidia.com/cuda/cuda-driver-api/structCUlaunchMemSyncDomainMap.html#structCUlaunchMemSyncDomainMap) for a specific stream / graph node / kernel launch. See [CU_LAUNCH_ATTRIBUTE_MEM_SYNC_DOMAIN](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg6f6565b334be6bb3134868e10bbdd331b57049dbe6c473013088dbc3cbc41139), [cuStreamSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1ga2c5fc0292861a42f264af6ca48be8c0 "Sets stream attribute."), [cuLaunchKernelEx](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1gb9c891eb6bb8f4089758e64c9c976db9 "Launches a CUDA function CUfunction or a CUDA kernel CUkernel with launch-time configuration."), [cuGraphKernelNodeSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html#group__CUDA__GRAPH_1gd888774df6c1d0774bee49ec9442eefc "Sets node attribute."). 

Memory operations done in kernels launched in different domains are considered system-scope distanced. In other words, a GPU scoped memory synchronization is not sufficient for memory order to be observed by kernels in another memory synchronization domain even if they are on the same GPU. 

######  Values 

CU_LAUNCH_MEM_SYNC_DOMAIN_DEFAULT = 0
    Launch kernels in the default domain 
CU_LAUNCH_MEM_SYNC_DOMAIN_REMOTE = 1
    Launch kernels in the remote domain 

enum CUlibraryOption
    

Library options to be specified with [cuLibraryLoadData()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g957f12ff5af4166f43c89d17cfb0a74d "Load a library with specified code and options.") or [cuLibraryLoadFromFile()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g88cff489fab37c7fd1985ceb61023205 "Load a library with specified file and options.")

######  Values 

CU_LIBRARY_HOST_UNIVERSAL_FUNCTION_AND_DATA_TABLE = 0
    
CU_LIBRARY_BINARY_IS_PRESERVED = 1
    Specifes that the argument `code` passed to [cuLibraryLoadData()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g957f12ff5af4166f43c89d17cfb0a74d "Load a library with specified code and options.") will be preserved. Specifying this option will let the driver know that `code` can be accessed at any point until [cuLibraryUnload()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g24969cb24138171edf465bc8669d5914 "Unloads a library."). The default behavior is for the driver to allocate and maintain its own copy of `code`. Note that this is only a memory usage optimization hint and the driver can choose to ignore it if required. Specifying this option with [cuLibraryLoadFromFile()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g88cff489fab37c7fd1985ceb61023205 "Load a library with specified file and options.") is invalid and will return [CUDA_ERROR_INVALID_VALUE](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggc6c391505e117393cc2558fff6bfc2e990696c86fcee1f536a1ec7d25867feeb). 
CU_LIBRARY_NUM_OPTIONS
    

enum CUlimit
    

Limits 

######  Values 

CU_LIMIT_STACK_SIZE = 0x00
    GPU thread stack size 
CU_LIMIT_PRINTF_FIFO_SIZE = 0x01
    GPU printf FIFO size 
CU_LIMIT_MALLOC_HEAP_SIZE = 0x02
    GPU malloc heap size 
CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH = 0x03
    GPU device runtime launch synchronize depth 
CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT = 0x04
    GPU device runtime pending launch count 
CU_LIMIT_MAX_L2_FETCH_GRANULARITY = 0x05
    A value between 0 and 128 that indicates the maximum fetch granularity of L2 (in Bytes). This is a hint 
CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 0x06
    A size in bytes for L2 persisting lines cache size 
CU_LIMIT_SHMEM_SIZE = 0x07
    A maximum size in bytes of shared memory available to CUDA kernels on a CIG context. Can only be queried, cannot be set 
CU_LIMIT_CIG_ENABLED = 0x08
    A non-zero value indicates this CUDA context is a CIG-enabled context. Can only be queried, cannot be set 
CU_LIMIT_CIG_SHMEM_FALLBACK_ENABLED = 0x09
    When set to zero, CUDA will fail to launch a kernel on a CIG context, instead of using the fallback path, if the kernel uses more shared memory than available 
CU_LIMIT_MAX
    

enum CUmemAccess_flags
    

Specifies the memory protection flags for mapping. 

######  Values 

CU_MEM_ACCESS_FLAGS_PROT_NONE = 0x0
    Default, make the address range not accessible 
CU_MEM_ACCESS_FLAGS_PROT_READ = 0x1
    Make the address range read accessible 
CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 0x3
    Make the address range read-write accessible 
CU_MEM_ACCESS_FLAGS_PROT_MAX = 0x7FFFFFFF
    

enum CUmemAllocationCompType
    

Specifies compression attribute for an allocation. 

######  Values 

CU_MEM_ALLOCATION_COMP_NONE = 0x0
    Allocating non-compressible memory 
CU_MEM_ALLOCATION_COMP_GENERIC = 0x1
    Allocating compressible memory 

enum CUmemAllocationGranularity_flags
    

Flag for requesting different optimal and required granularities for an allocation. 

######  Values 

CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0x0
    Minimum required granularity for allocation 
CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 0x1
    Recommended granularity for allocation for best performance 

enum CUmemAllocationHandleType
    

Flags for specifying particular handle types 

######  Values 

CU_MEM_HANDLE_TYPE_NONE = 0x0
    Does not allow any export mechanism. >
CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 0x1
    Allows a file descriptor to be used for exporting. Permitted only on POSIX systems. (int) 
CU_MEM_HANDLE_TYPE_WIN32 = 0x2
    Allows a Win32 NT handle to be used for exporting. (HANDLE) 
CU_MEM_HANDLE_TYPE_WIN32_KMT = 0x4
    Allows a Win32 KMT handle to be used for exporting. (D3DKMT_HANDLE) 
CU_MEM_HANDLE_TYPE_FABRIC = 0x8
    Allows a fabric handle to be used for exporting. (CUmemFabricHandle) 
CU_MEM_HANDLE_TYPE_MAX = 0x7FFFFFFF
    

enum CUmemAllocationType
    

Defines the allocation types available 

######  Values 

CU_MEM_ALLOCATION_TYPE_INVALID = 0x0
    
CU_MEM_ALLOCATION_TYPE_PINNED = 0x1
    This allocation type is 'pinned', i.e. cannot migrate from its current location while the application is actively using it 
CU_MEM_ALLOCATION_TYPE_MANAGED = 0x2
    This allocation type is managed memory 
CU_MEM_ALLOCATION_TYPE_MAX = 0x7FFFFFFF
    

enum CUmemAttach_flags
    

CUDA Mem Attach Flags 

######  Values 

CU_MEM_ATTACH_GLOBAL = 0x1
    Memory can be accessed by any stream on any device 
CU_MEM_ATTACH_HOST = 0x2
    Memory cannot be accessed by any stream on any device 
CU_MEM_ATTACH_SINGLE = 0x4
    Memory can only be accessed by a single stream on the associated device 

enum CUmemHandleType
    

Memory handle types 

######  Values 

CU_MEM_HANDLE_TYPE_GENERIC = 0
    

enum CUmemLocationType
    

Specifies the type of location 

######  Values 

CU_MEM_LOCATION_TYPE_INVALID = 0x0
    
CU_MEM_LOCATION_TYPE_NONE = 0x0
    Location is unspecified. This is used when creating a managed memory pool to indicate no preferred location for the pool 
CU_MEM_LOCATION_TYPE_DEVICE = 0x1
    Location is a device location, thus id is a device ordinal 
CU_MEM_LOCATION_TYPE_HOST = 0x2
    Location is host, id is ignored 
CU_MEM_LOCATION_TYPE_HOST_NUMA = 0x3
    Location is a host NUMA node, thus id is a host NUMA node id 
CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT = 0x4
    Location is a host NUMA node of the current thread, id is ignored 
CU_MEM_LOCATION_TYPE_INVISIBLE = 0x5
    Location is not visible but device is accessible, id is always CU_DEVICE_INVALID 
CU_MEM_LOCATION_TYPE_MAX = 0x7FFFFFFF
    

enum CUmemOperationType
    

Memory operation types 

######  Values 

CU_MEM_OPERATION_TYPE_MAP = 1
    
CU_MEM_OPERATION_TYPE_UNMAP = 2
    

enum CUmemPool_attribute
    

CUDA memory pool attributes 

######  Values 

CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES = 1
    (value type = int) Allow cuMemAllocAsync to use memory asynchronously freed in another streams as long as a stream ordering dependency of the allocating stream on the free action exists. Cuda events and null stream interactions can create the required stream ordered dependencies. (default enabled) 
CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC
    (value type = int) Allow reuse of already completed frees when there is no dependency between the free and allocation. (default enabled) 
CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES
    (value type = int) Allow cuMemAllocAsync to insert new stream dependencies in order to establish the stream ordering required to reuse a piece of memory released by cuMemFreeAsync (default enabled). 
CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
    (value type = cuuint64_t) Amount of reserved memory in bytes to hold onto before trying to release memory back to the OS. When more than the release threshold bytes of memory are held by the memory pool, the allocator will try to release memory back to the OS on the next call to stream, event or context synchronize. (default 0) 
CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT
    (value type = cuuint64_t) Amount of backing memory currently allocated for the mempool. 
CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH
    (value type = cuuint64_t) High watermark of backing memory allocated for the mempool since the last time it was reset. High watermark can only be reset to zero. 
CU_MEMPOOL_ATTR_USED_MEM_CURRENT
    (value type = cuuint64_t) Amount of memory from the pool that is currently in use by the application. 
CU_MEMPOOL_ATTR_USED_MEM_HIGH
    (value type = cuuint64_t) High watermark of the amount of memory from the pool that was in use by the application since the last time it was reset. High watermark can only be reset to zero. 
CU_MEMPOOL_ATTR_ALLOCATION_TYPE
    (value type = CUmemAllocationType) The allocation type of the mempool 
CU_MEMPOOL_ATTR_EXPORT_HANDLE_TYPES
    (value type = CUmemAllocationHandleType) Available export handle types for the mempool. For imported pools this value is always CU_MEM_HANDLE_TYPE_NONE as an imported pool cannot be re-exported 
CU_MEMPOOL_ATTR_LOCATION_ID
    (value type = int) The location id for the mempool. If the location type for this pool is CU_MEM_LOCATION_TYPE_INVISIBLE then ID will be CU_DEVICE_INVALID. 
CU_MEMPOOL_ATTR_LOCATION_TYPE
    (value type = CUmemLocationType) The location type for the mempool. For imported memory pools where the device is not directly visible to the importing process or pools imported via fabric handles across nodes this will be CU_MEM_LOCATION_TYPE_INVISIBLE. 
CU_MEMPOOL_ATTR_MAX_POOL_SIZE
    (value type = cuuint64_t) Maximum size of the pool in bytes, this value may be higher than what was initially passed to cuMemPoolCreate due to alignment requirements. A value of 0 indicates no maximum size. For CU_MEM_ALLOCATION_TYPE_MANAGED and IPC imported pools this value will be system dependent. 
CU_MEMPOOL_ATTR_HW_DECOMPRESS_ENABLED
    (value type = int) Indicates whether the pool has hardware compresssion enabled 

enum CUmemRangeFlags
    

Flag for requesting handle type for address range. 

######  Values 

CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE = 0x1
    Indicates that DMA_BUF handle should be mapped via PCIe BAR1 

enum CUmemRangeHandleType
    

Specifies the handle type for address range 

######  Values 

CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 0x1
    
CU_MEM_RANGE_HANDLE_TYPE_MAX = 0x7FFFFFFF
    

enum CUmem_advise
    

Memory advise values 

######  Values 

CU_MEM_ADVISE_SET_READ_MOSTLY = 1
    Data will mostly be read and only occasionally be written to 
CU_MEM_ADVISE_UNSET_READ_MOSTLY = 2
    Undo the effect of [CU_MEM_ADVISE_SET_READ_MOSTLY](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggcfe2ed2d4567745dd4ad41034136fff35a99fb44378c84c56668550b94157fc0)
CU_MEM_ADVISE_SET_PREFERRED_LOCATION = 3
    Set the preferred location for the data as the specified device 
CU_MEM_ADVISE_UNSET_PREFERRED_LOCATION = 4
    Clear the preferred location for the data 
CU_MEM_ADVISE_SET_ACCESSED_BY = 5
    Data will be accessed by the specified device, so prevent page faults as much as possible 
CU_MEM_ADVISE_UNSET_ACCESSED_BY = 6
    Let the Unified Memory subsystem decide on the page faulting policy for the specified device 

enum CUmemcpy3DOperandType
    

These flags allow applications to convey the operand type for individual copies specified in [cuMemcpy3DBatchAsync](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g97dd29d0e3490379a5cbdb21deb41f12 "Performs a batch of 3D memory copies asynchronously."). 

######  Values 

CU_MEMCPY_OPERAND_TYPE_POINTER = 0x1
    Memcpy operand is a valid pointer. 
CU_MEMCPY_OPERAND_TYPE_ARRAY = 0x2
    Memcpy operand is a CUarray. 
CU_MEMCPY_OPERAND_TYPE_MAX = 0x7FFFFFFF
    

enum CUmemcpyFlags
    

Flags to specify for copies within a batch. For more details see [cuMemcpyBatchAsync](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g6f1ff58e3065df3eb4b573dba77ad31f "Performs a batch of memory copies asynchronously."). 

######  Values 

CU_MEMCPY_FLAG_DEFAULT = 0x0
    
CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE = 0x1
    Hint to the driver to try and overlap the copy with compute work on the SMs. 

enum CUmemcpySrcAccessOrder
    

These flags allow applications to convey the source access ordering CUDA must maintain. The destination will always be accessed in stream order. 

######  Values 

CU_MEMCPY_SRC_ACCESS_ORDER_INVALID = 0x0
    Default invalid. 
CU_MEMCPY_SRC_ACCESS_ORDER_STREAM = 0x1
    Indicates that access to the source pointer must be in stream order. 
CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL = 0x2
    Indicates that access to the source pointer can be out of stream order and all accesses must be complete before the API call returns. This flag is suited for ephemeral sources (ex., stack variables) when it's known that no prior operations in the stream can be accessing the memory and also that the lifetime of the memory is limited to the scope that the source variable was declared in. Specifying this flag allows the driver to optimize the copy and removes the need for the user to synchronize the stream after the API call. 
CU_MEMCPY_SRC_ACCESS_ORDER_ANY = 0x3
    Indicates that access to the source pointer can be out of stream order and the accesses can happen even after the API call returns. This flag is suited for host pointers allocated outside CUDA (ex., via malloc) when it's known that no prior operations in the stream can be accessing the memory. Specifying this flag allows the driver to optimize the copy on certain platforms. 
CU_MEMCPY_SRC_ACCESS_ORDER_MAX = 0x7FFFFFFF
    

enum CUmemorytype
    

Memory types 

######  Values 

CU_MEMORYTYPE_HOST = 0x01
    Host memory 
CU_MEMORYTYPE_DEVICE = 0x02
    Device memory 
CU_MEMORYTYPE_ARRAY = 0x03
    Array memory 
CU_MEMORYTYPE_UNIFIED = 0x04
    Unified device or host memory 

enum CUmulticastGranularity_flags
    

Flags for querying different granularities for a multicast object 

######  Values 

CU_MULTICAST_GRANULARITY_MINIMUM = 0x0
    Minimum required granularity 
CU_MULTICAST_GRANULARITY_RECOMMENDED = 0x1
    Recommended granularity for best performance 

enum CUoccupancy_flags
    

Occupancy calculator flag 

######  Values 

CU_OCCUPANCY_DEFAULT = 0x0
    Default behavior 
CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE = 0x1
    Assume global caching is enabled and cannot be automatically turned off 

enum CUpointer_attribute
    

Pointer information 

######  Values 

CU_POINTER_ATTRIBUTE_CONTEXT = 1
    The [CUcontext](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gf9f5bd81658f866613785b3a0bb7d7d9) on which a pointer was allocated or registered 
CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2
    The [CUmemorytype](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g8a114cc994ad2e865c44ef3838eaec72) describing the physical location of a pointer 
CU_POINTER_ATTRIBUTE_DEVICE_POINTER = 3
    The address at which a pointer's memory may be accessed on the device 
CU_POINTER_ATTRIBUTE_HOST_POINTER = 4
    The address at which a pointer's memory may be accessed on the host 
CU_POINTER_ATTRIBUTE_P2P_TOKENS = 5
    A pair of tokens for use with the nv-p2p.h Linux kernel interface 
CU_POINTER_ATTRIBUTE_SYNC_MEMOPS = 6
    Synchronize every synchronous memory operation initiated on this region 
CU_POINTER_ATTRIBUTE_BUFFER_ID = 7
    A process-wide unique ID for an allocated memory region 
CU_POINTER_ATTRIBUTE_IS_MANAGED = 8
    Indicates if the pointer points to managed memory 
CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9
    A device ordinal of a device on which a pointer was allocated or registered 
CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE = 10
    1 if this pointer maps to an allocation that is suitable for [cudaIpcGetMemHandle](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g8a37f7dfafaca652391d0758b3667539), 0 otherwise 
CU_POINTER_ATTRIBUTE_RANGE_START_ADDR = 11
    Starting address for this requested pointer 
CU_POINTER_ATTRIBUTE_RANGE_SIZE = 12
    Size of the address range for this requested pointer 
CU_POINTER_ATTRIBUTE_MAPPED = 13
    1 if this pointer is in a valid address range that is mapped to a backing allocation, 0 otherwise 
CU_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES = 14
    Bitmask of allowed [CUmemAllocationHandleType](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g450a23153d86fce0afe30e25d63caef9) for this allocation 
CU_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE = 15
    1 if the memory this pointer is referencing can be used with the GPUDirect RDMA API 
CU_POINTER_ATTRIBUTE_ACCESS_FLAGS = 16
    Returns the access flags the device associated with the current context has on the corresponding memory referenced by the pointer given 
CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE = 17
    Returns the mempool handle for the allocation if it was allocated from a mempool. Otherwise returns NULL. 
CU_POINTER_ATTRIBUTE_MAPPING_SIZE = 18
    Size of the actual underlying mapping that the pointer belongs to 
CU_POINTER_ATTRIBUTE_MAPPING_BASE_ADDR = 19
    The start address of the mapping that the pointer belongs to 
CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID = 20
    A process-wide unique id corresponding to the physical allocation the pointer belongs to 
CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE = 21
    Returns in `*data` a boolean that indicates whether the pointer points to memory that is capable to be used for hardware accelerated decompression. 

enum CUprocessState
    

CUDA Process States 

######  Values 

CU_PROCESS_STATE_RUNNING = 0
    Default process state 
CU_PROCESS_STATE_LOCKED
    CUDA API locks are taken so further CUDA API calls will block 
CU_PROCESS_STATE_CHECKPOINTED
    Application memory contents have been checkpointed and underlying allocations and device handles have been released 
CU_PROCESS_STATE_FAILED
    Application entered an uncorrectable error during the checkpoint/restore process 

enum CUresourceViewFormat
    

Resource view format 

######  Values 

CU_RES_VIEW_FORMAT_NONE = 0x00
    No resource view format (use underlying resource format) 
CU_RES_VIEW_FORMAT_UINT_1X8 = 0x01
    1 channel unsigned 8-bit integers 
CU_RES_VIEW_FORMAT_UINT_2X8 = 0x02
    2 channel unsigned 8-bit integers 
CU_RES_VIEW_FORMAT_UINT_4X8 = 0x03
    4 channel unsigned 8-bit integers 
CU_RES_VIEW_FORMAT_SINT_1X8 = 0x04
    1 channel signed 8-bit integers 
CU_RES_VIEW_FORMAT_SINT_2X8 = 0x05
    2 channel signed 8-bit integers 
CU_RES_VIEW_FORMAT_SINT_4X8 = 0x06
    4 channel signed 8-bit integers 
CU_RES_VIEW_FORMAT_UINT_1X16 = 0x07
    1 channel unsigned 16-bit integers 
CU_RES_VIEW_FORMAT_UINT_2X16 = 0x08
    2 channel unsigned 16-bit integers 
CU_RES_VIEW_FORMAT_UINT_4X16 = 0x09
    4 channel unsigned 16-bit integers 
CU_RES_VIEW_FORMAT_SINT_1X16 = 0x0a
    1 channel signed 16-bit integers 
CU_RES_VIEW_FORMAT_SINT_2X16 = 0x0b
    2 channel signed 16-bit integers 
CU_RES_VIEW_FORMAT_SINT_4X16 = 0x0c
    4 channel signed 16-bit integers 
CU_RES_VIEW_FORMAT_UINT_1X32 = 0x0d
    1 channel unsigned 32-bit integers 
CU_RES_VIEW_FORMAT_UINT_2X32 = 0x0e
    2 channel unsigned 32-bit integers 
CU_RES_VIEW_FORMAT_UINT_4X32 = 0x0f
    4 channel unsigned 32-bit integers 
CU_RES_VIEW_FORMAT_SINT_1X32 = 0x10
    1 channel signed 32-bit integers 
CU_RES_VIEW_FORMAT_SINT_2X32 = 0x11
    2 channel signed 32-bit integers 
CU_RES_VIEW_FORMAT_SINT_4X32 = 0x12
    4 channel signed 32-bit integers 
CU_RES_VIEW_FORMAT_FLOAT_1X16 = 0x13
    1 channel 16-bit floating point 
CU_RES_VIEW_FORMAT_FLOAT_2X16 = 0x14
    2 channel 16-bit floating point 
CU_RES_VIEW_FORMAT_FLOAT_4X16 = 0x15
    4 channel 16-bit floating point 
CU_RES_VIEW_FORMAT_FLOAT_1X32 = 0x16
    1 channel 32-bit floating point 
CU_RES_VIEW_FORMAT_FLOAT_2X32 = 0x17
    2 channel 32-bit floating point 
CU_RES_VIEW_FORMAT_FLOAT_4X32 = 0x18
    4 channel 32-bit floating point 
CU_RES_VIEW_FORMAT_UNSIGNED_BC1 = 0x19
    Block compressed 1 
CU_RES_VIEW_FORMAT_UNSIGNED_BC2 = 0x1a
    Block compressed 2 
CU_RES_VIEW_FORMAT_UNSIGNED_BC3 = 0x1b
    Block compressed 3 
CU_RES_VIEW_FORMAT_UNSIGNED_BC4 = 0x1c
    Block compressed 4 unsigned 
CU_RES_VIEW_FORMAT_SIGNED_BC4 = 0x1d
    Block compressed 4 signed 
CU_RES_VIEW_FORMAT_UNSIGNED_BC5 = 0x1e
    Block compressed 5 unsigned 
CU_RES_VIEW_FORMAT_SIGNED_BC5 = 0x1f
    Block compressed 5 signed 
CU_RES_VIEW_FORMAT_UNSIGNED_BC6H = 0x20
    Block compressed 6 unsigned half-float 
CU_RES_VIEW_FORMAT_SIGNED_BC6H = 0x21
    Block compressed 6 signed half-float 
CU_RES_VIEW_FORMAT_UNSIGNED_BC7 = 0x22
    Block compressed 7 

enum CUresourcetype
    

Resource types 

######  Values 

CU_RESOURCE_TYPE_ARRAY = 0x00
    Array resource 
CU_RESOURCE_TYPE_MIPMAPPED_ARRAY = 0x01
    Mipmapped array resource 
CU_RESOURCE_TYPE_LINEAR = 0x02
    Linear resource 
CU_RESOURCE_TYPE_PITCH2D = 0x03
    Pitch 2D resource 

enum CUresult
    

Error codes 

######  Values 

CUDA_SUCCESS = 0
    The API call returned with no errors. In the case of query calls, this also means that the operation being queried is complete (see [cuEventQuery()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html#group__CUDA__EVENT_1g6f0704d755066b0ee705749ae911deef "Queries an event's status.") and [cuStreamQuery()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g1b0d24bbe97fa68e4bc511fb6adfeb0b "Determine status of a compute stream.")). 
CUDA_ERROR_INVALID_VALUE = 1
    This indicates that one or more of the parameters passed to the API call is not within an acceptable range of values. 
CUDA_ERROR_OUT_OF_MEMORY = 2
    The API call failed because it was unable to allocate enough memory or other resources to perform the requested operation. 
CUDA_ERROR_NOT_INITIALIZED = 3
    This indicates that the CUDA driver has not been initialized with [cuInit()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__INITIALIZE.html#group__CUDA__INITIALIZE_1g0a2f1517e1bd8502c7194c3a8c134bc3 "Initialize the CUDA driver API Initializes the driver API and must be called before any other function from the driver API in the current process. Currently, the Flags parameter must be 0. If cuInit\(\) has not been called, any function from the driver API will return CUDA_ERROR_NOT_INITIALIZED.") or that initialization has failed. 
CUDA_ERROR_DEINITIALIZED = 4
    This indicates that the CUDA driver is in the process of shutting down. 
CUDA_ERROR_PROFILER_DISABLED = 5
    This indicates profiler is not initialized for this run. This can happen when the application is running with external profiling tools like visual profiler. 
CUDA_ERROR_PROFILER_NOT_INITIALIZED = 6
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000065)

This error return is deprecated as of CUDA 5.0. It is no longer an error to attempt to enable/disable the profiling via [cuProfilerStart](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PROFILER.html#group__CUDA__PROFILER_1g8a5314de2292c2efac83ac7fcfa9190e "Enable profiling.") or [cuProfilerStop](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PROFILER.html#group__CUDA__PROFILER_1g4d8edef6174fd90165e6ac838f320a5f "Disable profiling.") without initialization. 

CUDA_ERROR_PROFILER_ALREADY_STARTED = 7
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000066)

This error return is deprecated as of CUDA 5.0. It is no longer an error to call [cuProfilerStart()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PROFILER.html#group__CUDA__PROFILER_1g8a5314de2292c2efac83ac7fcfa9190e "Enable profiling.") when profiling is already enabled. 

CUDA_ERROR_PROFILER_ALREADY_STOPPED = 8
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000067)

This error return is deprecated as of CUDA 5.0. It is no longer an error to call [cuProfilerStop()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PROFILER.html#group__CUDA__PROFILER_1g4d8edef6174fd90165e6ac838f320a5f "Disable profiling.") when profiling is already disabled. 

CUDA_ERROR_STUB_LIBRARY = 34
    This indicates that the CUDA driver that the application has loaded is a stub library. Applications that run with the stub rather than a real driver loaded will result in CUDA API returning this error. 
CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER = 36
    This indicates that the API call requires a newer CUDA driver than the one currently installed. Users should install an updated NVIDIA CUDA driver to allow the API call to succeed. 
CUDA_ERROR_DEVICE_UNAVAILABLE = 46
    This indicates that requested CUDA device is unavailable at the current time. Devices are often unavailable due to use of [CU_COMPUTEMODE_EXCLUSIVE_PROCESS](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg637aab2eadb52e1c1c048b8bad9592d1548bd978657bfc572652dfaf2650209c) or [CU_COMPUTEMODE_PROHIBITED](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg637aab2eadb52e1c1c048b8bad9592d1db8a226241187db3b1f41999bb70eb47). 
CUDA_ERROR_NO_DEVICE = 100
    This indicates that no CUDA-capable devices were detected by the installed CUDA driver. 
CUDA_ERROR_INVALID_DEVICE = 101
    This indicates that the device ordinal supplied by the user does not correspond to a valid CUDA device or that the action requested is invalid for the specified device. 
CUDA_ERROR_DEVICE_NOT_LICENSED = 102
    This error indicates that the Grid license is not applied. 
CUDA_ERROR_INVALID_IMAGE = 200
    This indicates that the device kernel image is invalid. This can also indicate an invalid CUDA module. 
CUDA_ERROR_INVALID_CONTEXT = 201
    This most frequently indicates that there is no context bound to the current thread. This can also be returned if the context passed to an API call is not a valid handle (such as a context that has had [cuCtxDestroy()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html#group__CUDA__CTX_1g27a365aebb0eb548166309f58a1e8b8e "Destroy a CUDA context.") invoked on it). This can also be returned if a user mixes different API versions (i.e. 3010 context with 3020 API calls). See [cuCtxGetApiVersion()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html#group__CUDA__CTX_1g088a90490dafca5893ef6fbebc8de8fb "Gets the context's API version.") for more details. This can also be returned if the green context passed to an API call was not converted to a [CUcontext](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gf9f5bd81658f866613785b3a0bb7d7d9) using [cuCtxFromGreenCtx](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html#group__CUDA__GREEN__CONTEXTS_1gf0779ec72ce1d5d7eb003d7d9b25afcb "Returns a CUcontext handle for a green context.") API. 
CUDA_ERROR_CONTEXT_ALREADY_CURRENT = 202
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000068)

This error return is deprecated as of CUDA 3.2. It is no longer an error to attempt to push the active context via [cuCtxPushCurrent()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html#group__CUDA__CTX_1gb02d4c850eb16f861fe5a29682cc90ba "Pushes a context on the current CPU thread."). 

This indicated that the context being supplied as a parameter to the API call was already the active context. 

CUDA_ERROR_MAP_FAILED = 205
    This indicates that a map or register operation has failed. 
CUDA_ERROR_UNMAP_FAILED = 206
    This indicates that an unmap or unregister operation has failed. 
CUDA_ERROR_ARRAY_IS_MAPPED = 207
    This indicates that the specified array is currently mapped and thus cannot be destroyed. 
CUDA_ERROR_ALREADY_MAPPED = 208
    This indicates that the resource is already mapped. 
CUDA_ERROR_NO_BINARY_FOR_GPU = 209
    This indicates that there is no kernel image available that is suitable for the device. This can occur when a user specifies code generation options for a particular CUDA source file that do not include the corresponding device configuration. 
CUDA_ERROR_ALREADY_ACQUIRED = 210
    This indicates that a resource has already been acquired. 
CUDA_ERROR_NOT_MAPPED = 211
    This indicates that a resource is not mapped. 
CUDA_ERROR_NOT_MAPPED_AS_ARRAY = 212
    This indicates that a mapped resource is not available for access as an array. 
CUDA_ERROR_NOT_MAPPED_AS_POINTER = 213
    This indicates that a mapped resource is not available for access as a pointer. 
CUDA_ERROR_ECC_UNCORRECTABLE = 214
    This indicates that an uncorrectable ECC error was detected during execution. 
CUDA_ERROR_UNSUPPORTED_LIMIT = 215
    This indicates that the [CUlimit](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ge24c2d4214af24139020f1aecaf32665) passed to the API call is not supported by the active device. 
CUDA_ERROR_CONTEXT_ALREADY_IN_USE = 216
    This indicates that the [CUcontext](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gf9f5bd81658f866613785b3a0bb7d7d9) passed to the API call can only be bound to a single CPU thread at a time but is already bound to a CPU thread. 
CUDA_ERROR_PEER_ACCESS_UNSUPPORTED = 217
    This indicates that peer access is not supported across the given devices. 
CUDA_ERROR_INVALID_PTX = 218
    This indicates that a PTX JIT compilation failed. 
CUDA_ERROR_INVALID_GRAPHICS_CONTEXT = 219
    This indicates an error with OpenGL or DirectX context. 
CUDA_ERROR_NVLINK_UNCORRECTABLE = 220
    This indicates that an uncorrectable NVLink error was detected during the execution. 
CUDA_ERROR_JIT_COMPILER_NOT_FOUND = 221
    This indicates that the PTX JIT compiler library was not found. 
CUDA_ERROR_UNSUPPORTED_PTX_VERSION = 222
    This indicates that the provided PTX was compiled with an unsupported toolchain. 
CUDA_ERROR_JIT_COMPILATION_DISABLED = 223
    This indicates that the PTX JIT compilation was disabled. 
CUDA_ERROR_UNSUPPORTED_EXEC_AFFINITY = 224
    This indicates that the [CUexecAffinityType](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g14e6345acf2bda65be91eda77cf03f5c) passed to the API call is not supported by the active device. 
CUDA_ERROR_UNSUPPORTED_DEVSIDE_SYNC = 225
    This indicates that the code to be compiled by the PTX JIT contains unsupported call to cudaDeviceSynchronize. 
CUDA_ERROR_CONTAINED = 226
    This indicates that an exception occurred on the device that is now contained by the GPU's error containment capability. Common causes are - a. Certain types of invalid accesses of peer GPU memory over nvlink b. Certain classes of hardware errors This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_INVALID_SOURCE = 300
    This indicates that the device kernel source is invalid. This includes compilation/linker errors encountered in device code or user error. 
CUDA_ERROR_FILE_NOT_FOUND = 301
    This indicates that the file specified was not found. 
CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND = 302
    This indicates that a link to a shared object failed to resolve. 
CUDA_ERROR_SHARED_OBJECT_INIT_FAILED = 303
    This indicates that initialization of a shared object failed. 
CUDA_ERROR_OPERATING_SYSTEM = 304
    This indicates that an OS call failed. 
CUDA_ERROR_INVALID_HANDLE = 400
    This indicates that a resource handle passed to the API call was not valid. Resource handles are opaque types like [CUstream](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gb946c7f02e09efd788a204718015d88a) and [CUevent](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g6d740185cf0953636d4ae37f68d7559b). 
CUDA_ERROR_ILLEGAL_STATE = 401
    This indicates that a resource required by the API call is not in a valid state to perform the requested operation. 
CUDA_ERROR_LOSSY_QUERY = 402
    This indicates an attempt was made to introspect an object in a way that would discard semantically important information. This is either due to the object using funtionality newer than the API version used to introspect it or omission of optional return arguments. 
CUDA_ERROR_NOT_FOUND = 500
    This indicates that a named symbol was not found. Examples of symbols are global/constant variable names, driver function names, texture names, and surface names. 
CUDA_ERROR_NOT_READY = 600
    This indicates that asynchronous operations issued previously have not completed yet. This result is not actually an error, but must be indicated differently than [CUDA_SUCCESS](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggc6c391505e117393cc2558fff6bfc2e9a0eed720f8a87cd1c5fd1c453bc7a03d) (which indicates completion). Calls that may return this value include [cuEventQuery()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html#group__CUDA__EVENT_1g6f0704d755066b0ee705749ae911deef "Queries an event's status.") and [cuStreamQuery()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g1b0d24bbe97fa68e4bc511fb6adfeb0b "Determine status of a compute stream."). 
CUDA_ERROR_ILLEGAL_ADDRESS = 700
    While executing a kernel, the device encountered a load or store instruction on an invalid memory address. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES = 701
    This indicates that a launch did not occur because it did not have appropriate resources. This error usually indicates that the user has attempted to pass too many arguments to the device kernel, or the kernel launch specifies too many threads for the kernel's register count. Passing arguments of the wrong size (i.e. a 64-bit pointer when a 32-bit int is expected) is equivalent to passing too many arguments and can also result in this error. 
CUDA_ERROR_LAUNCH_TIMEOUT = 702
    This indicates that the device kernel took too long to execute. This can only occur if timeouts are enabled - see the device attribute [CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a3019c82d47b139b18af14b30db46aeccf) for more information. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_LAUNCH_INCOMPATIBLE_TEXTURING = 703
    This error indicates a kernel launch that uses an incompatible texturing mode. 
CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED = 704
    This error indicates that a call to [cuCtxEnablePeerAccess()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PEER__ACCESS.html#group__CUDA__PEER__ACCESS_1g0889ec6728e61c05ed359551d67b3f5a "Enables direct access to memory allocations in a peer context.") is trying to re-enable peer access to a context which has already had peer access to it enabled. 
CUDA_ERROR_PEER_ACCESS_NOT_ENABLED = 705
    This error indicates that [cuCtxDisablePeerAccess()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PEER__ACCESS.html#group__CUDA__PEER__ACCESS_1g5b4b6936ea868d4954ce4d841a3b4810 "Disables direct access to memory allocations in a peer context and unregisters any registered allocations.") is trying to disable peer access which has not been enabled yet via [cuCtxEnablePeerAccess()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PEER__ACCESS.html#group__CUDA__PEER__ACCESS_1g0889ec6728e61c05ed359551d67b3f5a "Enables direct access to memory allocations in a peer context."). 
CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE = 708
    This error indicates that the primary context for the specified device has already been initialized. 
CUDA_ERROR_CONTEXT_IS_DESTROYED = 709
    This error indicates that the context current to the calling thread has been destroyed using [cuCtxDestroy](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html#group__CUDA__CTX_1g27a365aebb0eb548166309f58a1e8b8e "Destroy a CUDA context."), or is a primary context which has not yet been initialized. 
CUDA_ERROR_ASSERT = 710
    A device-side assert triggered during kernel execution. The context cannot be used anymore, and must be destroyed. All existing device memory allocations from this context are invalid and must be reconstructed if the program is to continue using CUDA. 
CUDA_ERROR_TOO_MANY_PEERS = 711
    This error indicates that the hardware resources required to enable peer access have been exhausted for one or more of the devices passed to [cuCtxEnablePeerAccess()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PEER__ACCESS.html#group__CUDA__PEER__ACCESS_1g0889ec6728e61c05ed359551d67b3f5a "Enables direct access to memory allocations in a peer context."). 
CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED = 712
    This error indicates that the memory range passed to [cuMemHostRegister()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1gf0a9fe11544326dabd743b7aa6b54223 "Registers an existing host memory range for use by CUDA.") has already been registered. 
CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED = 713
    This error indicates that the pointer passed to [cuMemHostUnregister()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEM.html#group__CUDA__MEM_1g63f450c8125359be87b7623b1c0b2a14 "Unregisters a memory range that was registered with cuMemHostRegister.") does not correspond to any currently registered memory region. 
CUDA_ERROR_HARDWARE_STACK_ERROR = 714
    While executing a kernel, the device encountered a stack error. This can be due to stack corruption or exceeding the stack size limit. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_ILLEGAL_INSTRUCTION = 715
    While executing a kernel, the device encountered an illegal instruction. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_MISALIGNED_ADDRESS = 716
    While executing a kernel, the device encountered a load or store instruction on a memory address which is not aligned. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_INVALID_ADDRESS_SPACE = 717
    While executing a kernel, the device encountered an instruction which can only operate on memory locations in certain address spaces (global, shared, or local), but was supplied a memory address not belonging to an allowed address space. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_INVALID_PC = 718
    While executing a kernel, the device program counter wrapped its address space. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_LAUNCH_FAILED = 719
    An exception occurred on the device while executing a kernel. Common causes include dereferencing an invalid device pointer and accessing out of bounds shared memory. Less common cases can be system specific - more information about these cases can be found in the system specific user guide. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE = 720
    This error indicates that the number of blocks launched per grid for a kernel that was launched via either [cuLaunchCooperativeKernel](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g06d753134145c4584c0c62525c1894cb "Launches a CUDA function CUfunction or a CUDA kernel CUkernel where thread blocks can cooperate and synchronize as they execute.") or [cuLaunchCooperativeKernelMultiDevice](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC__DEPRECATED.html#group__CUDA__EXEC__DEPRECATED_1g1d34025bc4f8fcec82fbcfc18d07a6e2 "Launches CUDA functions on multiple devices where thread blocks can cooperate and synchronize as they execute.") exceeds the maximum number of blocks as allowed by [cuOccupancyMaxActiveBlocksPerMultiprocessor](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__OCCUPANCY.html#group__CUDA__OCCUPANCY_1gcc6e1094d05cba2cee17fe33ddd04a98 "Returns occupancy of a function.") or [cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__OCCUPANCY.html#group__CUDA__OCCUPANCY_1g8f1da4d4983e5c3025447665423ae2c2 "Returns occupancy of a function.") times the number of multiprocessors as specified by the device attribute [CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a3b92d0a38a94a3f61d4c53e00114afcaa). 
CUDA_ERROR_TENSOR_MEMORY_LEAK = 721
    An exception occurred on the device while exiting a kernel using tensor memory: the tensor memory was not completely deallocated. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_NOT_PERMITTED = 800
    This error indicates that the attempted operation is not permitted. 
CUDA_ERROR_NOT_SUPPORTED = 801
    This error indicates that the attempted operation is not supported on the current system or device. 
CUDA_ERROR_SYSTEM_NOT_READY = 802
    This error indicates that the system is not yet ready to start any CUDA work. To continue using CUDA, verify the system configuration is in a valid state and all required driver daemons are actively running. More information about this error can be found in the system specific user guide. 
CUDA_ERROR_SYSTEM_DRIVER_MISMATCH = 803
    This error indicates that there is a mismatch between the versions of the display driver and the CUDA driver. Refer to the compatibility documentation for supported versions. 
CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE = 804
    This error indicates that the system was upgraded to run with forward compatibility but the visible hardware detected by CUDA does not support this configuration. Refer to the compatibility documentation for the supported hardware matrix or ensure that only supported hardware is visible during initialization via the CUDA_VISIBLE_DEVICES environment variable. 
CUDA_ERROR_MPS_CONNECTION_FAILED = 805
    This error indicates that the MPS client failed to connect to the MPS control daemon or the MPS server. 
CUDA_ERROR_MPS_RPC_FAILURE = 806
    This error indicates that the remote procedural call between the MPS server and the MPS client failed. 
CUDA_ERROR_MPS_SERVER_NOT_READY = 807
    This error indicates that the MPS server is not ready to accept new MPS client requests. This error can be returned when the MPS server is in the process of recovering from a fatal failure. 
CUDA_ERROR_MPS_MAX_CLIENTS_REACHED = 808
    This error indicates that the hardware resources required to create MPS client have been exhausted. 
CUDA_ERROR_MPS_MAX_CONNECTIONS_REACHED = 809
    This error indicates the the hardware resources required to support device connections have been exhausted. 
CUDA_ERROR_MPS_CLIENT_TERMINATED = 810
    This error indicates that the MPS client has been terminated by the server. To continue using CUDA, the process must be terminated and relaunched. 
CUDA_ERROR_CDP_NOT_SUPPORTED = 811
    This error indicates that the module is using CUDA Dynamic Parallelism, but the current configuration, like MPS, does not support it. 
CUDA_ERROR_CDP_VERSION_MISMATCH = 812
    This error indicates that a module contains an unsupported interaction between different versions of CUDA Dynamic Parallelism. 
CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED = 900
    This error indicates that the operation is not permitted when the stream is capturing. 
CUDA_ERROR_STREAM_CAPTURE_INVALIDATED = 901
    This error indicates that the current capture sequence on the stream has been invalidated due to a previous error. 
CUDA_ERROR_STREAM_CAPTURE_MERGE = 902
    This error indicates that the operation would have resulted in a merge of two independent capture sequences. 
CUDA_ERROR_STREAM_CAPTURE_UNMATCHED = 903
    This error indicates that the capture was not initiated in this stream. 
CUDA_ERROR_STREAM_CAPTURE_UNJOINED = 904
    This error indicates that the capture sequence contains a fork that was not joined to the primary stream. 
CUDA_ERROR_STREAM_CAPTURE_ISOLATION = 905
    This error indicates that a dependency would have been created which crosses the capture sequence boundary. Only implicit in-stream ordering dependencies are allowed to cross the boundary. 
CUDA_ERROR_STREAM_CAPTURE_IMPLICIT = 906
    This error indicates a disallowed implicit dependency on a current capture sequence from cudaStreamLegacy. 
CUDA_ERROR_CAPTURED_EVENT = 907
    This error indicates that the operation is not permitted on an event which was last recorded in a capturing stream. 
CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD = 908
    A stream capture sequence not initiated with the CU_STREAM_CAPTURE_MODE_RELAXED argument to [cuStreamBeginCapture](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g767167da0bbf07157dc20b6c258a2143 "Begins graph capture on a stream.") was passed to [cuStreamEndCapture](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g03dab8b2ba76b00718955177a929970c "Ends capture on a stream, returning the captured graph.") in a different thread. 
CUDA_ERROR_TIMEOUT = 909
    This error indicates that the timeout specified for the wait operation has lapsed. 
CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE = 910
    This error indicates that the graph update was not performed because it included changes which violated constraints specific to instantiated graph update. 
CUDA_ERROR_EXTERNAL_DEVICE = 911
    This indicates that an error has occurred in a device outside of GPU. It can be a synchronous error w.r.t. CUDA API or an asynchronous error from the external device. In case of asynchronous error, it means that if cuda was waiting for an external device's signal before consuming shared data, the external device signaled an error indicating that the data is not valid for consumption. This leaves the process in an inconsistent state and any further CUDA work will return the same error. To continue using CUDA, the process must be terminated and relaunched. In case of synchronous error, it means that one or more external devices have encountered an error and cannot complete the operation. 
CUDA_ERROR_INVALID_CLUSTER_SIZE = 912
    Indicates a kernel launch error due to cluster misconfiguration. 
CUDA_ERROR_FUNCTION_NOT_LOADED = 913
    Indiciates a function handle is not loaded when calling an API that requires a loaded function. 
CUDA_ERROR_INVALID_RESOURCE_TYPE = 914
    This error indicates one or more resources passed in are not valid resource types for the operation. 
CUDA_ERROR_INVALID_RESOURCE_CONFIGURATION = 915
    This error indicates one or more resources are insufficient or non-applicable for the operation. 
CUDA_ERROR_KEY_ROTATION = 916
    This error indicates that an error happened during the key rotation sequence. 
CUDA_ERROR_STREAM_DETACHED = 917
    This error indicates that the requested operation is not permitted because the stream is in a detached state. This can occur if the green context associated with the stream has been destroyed, limiting the stream's operational capabilities. 
CUDA_ERROR_GRAPH_RECAPTURE_FAILURE = 918
    This error indicates that a graph recapture failed and had to be terminated. 
CUDA_ERROR_UNKNOWN = 999
    This indicates that an unknown internal error has occurred. 

enum CUsharedMemoryMode
    

Shared memory related attributes for use with [cuLaunchKernelEx](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1gb9c891eb6bb8f4089758e64c9c976db9 "Launches a CUDA function CUfunction or a CUDA kernel CUkernel with launch-time configuration.")

######  Values 

CU_SHARED_MEMORY_MODE_DEFAULT = 0
    The default to use for shared memory on launch - uses current function attribute for [CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gg9d955dde0904a9b43ca4d875ac1551bc75b33d145e83462ef7292575015be03e)
CU_SHARED_MEMORY_MODE_REQUIRE_PORTABLE = 1
    Specifies that the dynamic shared size bytes requested must be a portable size within the bounds of [CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a3708d91d4570063af37ee8e722d0cf32c)
CU_SHARED_MEMORY_MODE_ALLOW_NON_PORTABLE = 2
    Specifies that the dynamic shared size bytes requested may be a non-portable size but still within the bounds of [CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a3e788564c0a95b866dc624fbc1b49dab3)

enum CUshared_carveout
    

Shared memory carveout configurations. These may be passed to [cuFuncSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html#group__CUDA__EXEC_1g0e37dce0173bc883aa1e5b14dd747f26 "Sets information about a function.") or [cuKernelSetAttribute](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__LIBRARY.html#group__CUDA__LIBRARY_1g1093ade718915249de3b14320d567067 "Sets information about a kernel.")

######  Values 

CU_SHAREDMEM_CARVEOUT_DEFAULT = -1
    No preference for shared memory or L1 (default) 
CU_SHAREDMEM_CARVEOUT_MAX_SHARED = 100
    Prefer maximum available shared memory, minimum L1 cache 
CU_SHAREDMEM_CARVEOUT_MAX_L1 = 0
    Prefer maximum available L1 cache, minimum shared memory 

enum CUsharedconfig
    

###### [Deprecated](https://docs.nvidia.com/cuda/cuda-driver-api/deprecated.html#deprecated__deprecated_1_deprecated000001)

Shared memory configurations 

######  Values 

CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE = 0x00
    set default shared memory bank size 
CU_SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE = 0x01
    set shared memory bank width to four bytes 
CU_SHARED_MEM_CONFIG_EIGHT_BYTE_BANK_SIZE = 0x02
    set shared memory bank width to eight bytes 

enum CUstreamAtomicReductionDataType
    

Atomic reduction data types for CUstreamBatchMemOpParams::atomicReduction::dataType 

######  Values 

CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_32 = CU_ATOMIC_CAPABILITY_UNSIGNED|CU_ATOMIC_CAPABILITY_SCALAR_32|CU_ATOMIC_CAPABILITY_REDUCTION
    
CU_STREAM_ATOMIC_REDUCTION_UNSIGNED_64 = CU_ATOMIC_CAPABILITY_UNSIGNED|CU_ATOMIC_CAPABILITY_SCALAR_64|CU_ATOMIC_CAPABILITY_REDUCTION
    

enum CUstreamAtomicReductionOpType
    

Atomic reduction operation types for CUstreamBatchMemOpParams::atomicReduction::reductionOp 

######  Values 

CU_STREAM_ATOMIC_REDUCTION_OP_OR = CU_ATOMIC_OPERATION_OR
    Performs an atomic OR: *(address) = *(address) | value 
CU_STREAM_ATOMIC_REDUCTION_OP_AND = CU_ATOMIC_OPERATION_AND
    Performs an atomic AND: *(address) = *(address) & value 
CU_STREAM_ATOMIC_REDUCTION_OP_ADD = CU_ATOMIC_OPERATION_INTEGER_ADD
    Performs an atomic ADD: *(address) = *(address) + value 

enum CUstreamBatchMemOpType
    

Operations for [cuStreamBatchMemOp](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g764c442de9b671f9dec856e8ae531ed1 "Batch operations to synchronize the stream via memory operations.")

######  Values 

CU_STREAM_MEM_OP_WAIT_VALUE_32 = 1
    Represents a [cuStreamWaitValue32](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g629856339de7bc6606047385addbb398 "Wait on a memory location.") operation 
CU_STREAM_MEM_OP_WRITE_VALUE_32 = 2
    Represents a [cuStreamWriteValue32](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g091455366d56dc2f1f69726aafa369b0 "Write a value to memory.") operation 
CU_STREAM_MEM_OP_WAIT_VALUE_64 = 4
    Represents a [cuStreamWaitValue64](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g6910c1258c5f15aa5d699f0fd60d6933 "Wait on a memory location.") operation 
CU_STREAM_MEM_OP_WRITE_VALUE_64 = 5
    Represents a [cuStreamWriteValue64](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1gc8af1e8b96d7561840affd5217dd6830 "Write a value to memory.") operation 
CU_STREAM_MEM_OP_BARRIER = 6
    Insert a memory barrier of the specified type 
CU_STREAM_MEM_OP_ATOMIC_REDUCTION = 8
    Perform a atomic reduction. See CUstreamBatchMemOpParams::atomicReduction 
CU_STREAM_MEM_OP_FLUSH_REMOTE_WRITES = 3
    This has the same effect as [CU_STREAM_WAIT_VALUE_FLUSH](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1ggf16864e8693d888f8178067470001b215dd93e7173619c943fae495568f4d771), but as a standalone operation. 

enum CUstreamCaptureMode
    

Possible modes for stream capture thread interactions. For more details see [cuStreamBeginCapture](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g767167da0bbf07157dc20b6c258a2143 "Begins graph capture on a stream.") and [cuThreadExchangeStreamCaptureMode](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g378135b262f02a43a7caeab239ae493d "Swaps the stream capture interaction mode for a thread.")

######  Values 

CU_STREAM_CAPTURE_MODE_GLOBAL = 0
    
CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1
    
CU_STREAM_CAPTURE_MODE_RELAXED = 2
    

enum CUstreamCaptureStatus
    

Possible stream capture statuses returned by [cuStreamIsCapturing](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g37823c49206e3704ae23c7ad78560bca "Returns a stream's capture status.")

######  Values 

CU_STREAM_CAPTURE_STATUS_NONE = 0
    Stream is not capturing 
CU_STREAM_CAPTURE_STATUS_ACTIVE = 1
    Stream is actively capturing 
CU_STREAM_CAPTURE_STATUS_INVALIDATED = 2
    Stream is part of a capture sequence that has been invalidated, but not terminated 

enum CUstreamMemoryBarrier_flags
    

Flags for [CUstreamBatchMemOpParams::memoryBarrier](https://docs.nvidia.com/cuda/cuda-driver-api/unionCUstreamBatchMemOpParams__v1.html#unionCUstreamBatchMemOpParams__v1_16133c06182986968a5f5e381194566ef)

######  Values 

CU_STREAM_MEMORY_BARRIER_TYPE_SYS = 0x0
    System-wide memory barrier. 
CU_STREAM_MEMORY_BARRIER_TYPE_GPU = 0x1
    Limit memory barrier scope to the GPU. 

enum CUstreamUpdateCaptureDependencies_flags
    

Flags for [cuStreamUpdateCaptureDependencies](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html#group__CUDA__STREAM_1g0cd3210434f3e0796c492cfa0d4b4bd1 "Update the set of dependencies in a capturing stream.")

######  Values 

CU_STREAM_ADD_CAPTURE_DEPENDENCIES = 0x0
    Add new nodes to the dependency set 
CU_STREAM_SET_CAPTURE_DEPENDENCIES = 0x1
    Replace the dependency set with the new nodes 

enum CUstreamWaitValue_flags
    

Flags for [cuStreamWaitValue32](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g629856339de7bc6606047385addbb398 "Wait on a memory location.") and [cuStreamWaitValue64](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g6910c1258c5f15aa5d699f0fd60d6933 "Wait on a memory location.")

######  Values 

CU_STREAM_WAIT_VALUE_GEQ = 0x0
    Wait until (int32_t)(*addr - value) >= 0 (or int64_t for 64 bit values). Note this is a cyclic comparison which ignores wraparound. (Default behavior.) 
CU_STREAM_WAIT_VALUE_EQ = 0x1
    Wait until *addr == value. 
CU_STREAM_WAIT_VALUE_AND = 0x2
    Wait until (*addr & value) != 0. 
CU_STREAM_WAIT_VALUE_NOR = 0x3
    Wait until ~(*addr | value) != 0. Support for this operation can be queried with [cuDeviceGetAttribute()](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__DEVICE.html#group__CUDA__DEVICE_1g9c3e1414f0ad901d3278a4d6645fc266 "Returns information about the device.") and [CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a3be06f9c31c264e0b29be6cc6330b5047). 
CU_STREAM_WAIT_VALUE_FLUSH = 1<<30
    Follow the wait operation with a flush of outstanding remote writes. This means that, if a remote write operation is guaranteed to have reached the device before the wait can be satisfied, that write is guaranteed to be visible to downstream device work. The device is permitted to reorder remote writes internally. For example, this flag would be required if two remote writes arrive in a defined order, the wait is satisfied by the second write, and downstream work needs to observe the first write. Support for this operation is restricted to selected platforms and can be queried with [CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gge12b8a782bebe21b1ac0091bf9f4e2a34c702e528f71bf513ee0f3f32878ce9d). 

enum CUstreamWriteValue_flags
    

Flags for [cuStreamWriteValue32](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g091455366d56dc2f1f69726aafa369b0 "Write a value to memory.")

######  Values 

CU_STREAM_WRITE_VALUE_DEFAULT = 0x0
    Default behavior 
CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER = 0x1
    Permits the write to be reordered with writes which were issued before it, as a performance optimization. Normally, [cuStreamWriteValue32](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g091455366d56dc2f1f69726aafa369b0 "Write a value to memory.") will provide a memory fence before the write, which has similar semantics to __threadfence_system() but is scoped to the stream rather than a CUDA thread. This flag is not supported in the v2 API. 

enum CUstream_flags
    

Stream creation flags 

######  Values 

CU_STREAM_DEFAULT = 0x0
    Default stream flag 
CU_STREAM_NON_BLOCKING = 0x1
    Stream does not synchronize with stream 0 (the NULL stream) 

enum CUtensorMapDataType
    

Tensor map data type 

######  Values 

CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0
    
CU_TENSOR_MAP_DATA_TYPE_UINT16
    
CU_TENSOR_MAP_DATA_TYPE_UINT32
    
CU_TENSOR_MAP_DATA_TYPE_INT32
    
CU_TENSOR_MAP_DATA_TYPE_UINT64
    
CU_TENSOR_MAP_DATA_TYPE_INT64
    
CU_TENSOR_MAP_DATA_TYPE_FLOAT16
    
CU_TENSOR_MAP_DATA_TYPE_FLOAT32
    
CU_TENSOR_MAP_DATA_TYPE_FLOAT64
    
CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
    
CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ
    
CU_TENSOR_MAP_DATA_TYPE_TFLOAT32
    
CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ
    
CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B
    
CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B
    
CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B
    

enum CUtensorMapFloatOOBfill
    

Tensor map out-of-bounds fill type 

######  Values 

CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0
    
CU_TENSOR_MAP_FLOAT_OOB_FILL_NAN_REQUEST_ZERO_FMA
    

enum CUtensorMapIm2ColWideMode
    

Tensor map Im2Col wide mode 

######  Values 

CU_TENSOR_MAP_IM2COL_WIDE_MODE_W = 0
    
CU_TENSOR_MAP_IM2COL_WIDE_MODE_W128
    

enum CUtensorMapInterleave
    

Tensor map interleave layout type 

######  Values 

CU_TENSOR_MAP_INTERLEAVE_NONE = 0
    
CU_TENSOR_MAP_INTERLEAVE_16B
    
CU_TENSOR_MAP_INTERLEAVE_32B
    

enum CUtensorMapL2promotion
    

Tensor map L2 promotion type 

######  Values 

CU_TENSOR_MAP_L2_PROMOTION_NONE = 0
    
CU_TENSOR_MAP_L2_PROMOTION_L2_64B
    
CU_TENSOR_MAP_L2_PROMOTION_L2_128B
    
CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    

enum CUtensorMapSwizzle
    

Tensor map swizzling mode of shared memory banks 

######  Values 

CU_TENSOR_MAP_SWIZZLE_NONE = 0
    
CU_TENSOR_MAP_SWIZZLE_32B
    
CU_TENSOR_MAP_SWIZZLE_64B
    
CU_TENSOR_MAP_SWIZZLE_128B
    
CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B
    
CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B_FLIP_8B
    
CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B
    

enum CUuserObjectRetain_flags
    

Flags for retaining user object references for graphs 

######  Values 

CU_GRAPH_USER_OBJECT_MOVE = 1
    Transfer references from the caller rather than creating new references. 

enum CUuserObject_flags
    

Flags for user objects for graphs 

######  Values 

CU_USER_OBJECT_NO_DESTRUCTOR_SYNC = 1
    Indicates the destructor execution is not synchronized by any CUDA handle. 

enum cl_context_flags
    

NVCL context scheduling flags 

######  Values 

NVCL_CTX_SCHED_AUTO = 0x00
    Automatic scheduling 
NVCL_CTX_SCHED_SPIN = 0x01
    Set spin as default scheduling 
NVCL_CTX_SCHED_YIELD = 0x02
    Set yield as default scheduling 
NVCL_CTX_SCHED_BLOCKING_SYNC = 0x04
    Set blocking synchronization as default scheduling 

enum cl_event_flags
    

NVCL event scheduling flags 

######  Values 

NVCL_EVENT_SCHED_AUTO = 0x00
    Automatic scheduling 
NVCL_EVENT_SCHED_SPIN = 0x01
    Set spin as default scheduling 
NVCL_EVENT_SCHED_YIELD = 0x02
    Set yield as default scheduling 
NVCL_EVENT_SCHED_BLOCKING_SYNC = 0x04
    Set blocking synchronization as default scheduling 

* * *

![](https://docs.nvidia.com/cuda/common/formatting/NVIDIA-LogoBlack.svg)

[Privacy Policy](https://www.nvidia.com/en-us/about-nvidia/privacy-policy/) | [Manage My Privacy](https://www.nvidia.com/en-us/privacy-center/) | [Do Not Sell or Share My Data](https://www.nvidia.com/en-us/preferences/email-preferences/) | [Terms of Service](https://www.nvidia.com/en-us/about-nvidia/terms-of-service/) | [Accessibility](https://www.nvidia.com/en-us/about-nvidia/accessibility/) | [Corporate Policies](https://www.nvidia.com/en-us/about-nvidia/company-policies/) | [Product Security](https://www.nvidia.com/en-us/product-security/) | [Contact](https://www.nvidia.com/en-us/contact/)

Copyright © 2026 NVIDIA Corporation

![](https://docs.nvidia.com/akam/13/pixel_6b113568?a=dD1lNzc5ZTcxYjBjOTJjYzExZTc4MDc1NmJmYjdmNGEyNDkwM2Y1MjdkJmpzPW9mZg==)