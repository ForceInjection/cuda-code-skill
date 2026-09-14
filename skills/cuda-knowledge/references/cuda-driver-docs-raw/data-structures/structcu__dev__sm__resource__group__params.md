# 7.1. CU_DEV_SM_RESOURCE_GROUP_PARAMS

**Source:** [structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html)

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


[< Previous](https://docs.nvidia.com/cuda/cuda-driver-api/annotated.html) | [Next >](https://docs.nvidia.com/cuda/cuda-driver-api/structCUaccessPolicyWindow__v1.html)

CUDA Driver API ([PDF](https://docs.nvidia.com/cuda/pdf/CUDA_Driver_API.pdf)) \- v13.3.1 ([older](https://developer.nvidia.com/cuda-toolkit-archive)) \- Last updated June 29, 2026 \- [Send Feedback](mailto:CUDAIssues@nvidia.com?subject=CUDA%20Toolkit%20Documentation%20Feedback:%20CUDA%20Driver%20API)

## 7.1. CU_DEV_SM_RESOURCE_GROUP_PARAMS Struct Reference

## [[Green Contexts](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html#group__CUDA__GREEN__CONTEXTS)] 

Input data for splitting SMs 

### Public Variables

unsigned int [coscheduledSmCount](#structCU__DEV__SM__RESOURCE__GROUP__PARAMS_1d74fa2f8f443e12f751a54fe9a0f3921)
    
unsigned int [flags](#structCU__DEV__SM__RESOURCE__GROUP__PARAMS_183969af8031219adc255f587554ba41c)
    
unsigned int [preferredCoscheduledSmCount](#structCU__DEV__SM__RESOURCE__GROUP__PARAMS_1f538fee7dc6e49780541a6b8fe63d323)
    
unsigned int [smCount](#structCU__DEV__SM__RESOURCE__GROUP__PARAMS_10f3654a9674f01868c9323213c19dab1)
    

### Variables

unsigned int [CU_DEV_SM_RESOURCE_GROUP_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS)::[coscheduledSmCount](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS_1d74fa2f8f443e12f751a54fe9a0f3921) [inherited] 
    

The amount of co-scheduled SMs grouped together for locality purposes. 

unsigned int [CU_DEV_SM_RESOURCE_GROUP_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS)::[flags](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS_183969af8031219adc255f587554ba41c) [inherited] 
    

The flags set on this SM resource group. For possible values see [CUdevSmResourceGroup_flags](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html#group__CUDA__GREEN__CONTEXTS_1g69abf91a6df3c4ae504a234f9beb4482). 

unsigned int [CU_DEV_SM_RESOURCE_GROUP_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS)::[preferredCoscheduledSmCount](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS_1f538fee7dc6e49780541a6b8fe63d323) [inherited] 
    

When possible, combine co-scheduled groups together into larger groups of this size. 

unsigned int [CU_DEV_SM_RESOURCE_GROUP_PARAMS](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS)::[smCount](https://docs.nvidia.com/cuda/cuda-driver-api/structCU__DEV__SM__RESOURCE__GROUP__PARAMS.html#structCU__DEV__SM__RESOURCE__GROUP__PARAMS_10f3654a9674f01868c9323213c19dab1) [inherited] 
    

The amount of SMs available in this resource. 

* * *

![](https://docs.nvidia.com/cuda/common/formatting/NVIDIA-LogoBlack.svg)

[Privacy Policy](https://www.nvidia.com/en-us/about-nvidia/privacy-policy/) | [Manage My Privacy](https://www.nvidia.com/en-us/privacy-center/) | [Do Not Sell or Share My Data](https://www.nvidia.com/en-us/preferences/email-preferences/) | [Terms of Service](https://www.nvidia.com/en-us/about-nvidia/terms-of-service/) | [Accessibility](https://www.nvidia.com/en-us/about-nvidia/accessibility/) | [Corporate Policies](https://www.nvidia.com/en-us/about-nvidia/company-policies/) | [Product Security](https://www.nvidia.com/en-us/product-security/) | [Contact](https://www.nvidia.com/en-us/contact/)

Copyright © 2026 NVIDIA Corporation

![](https://docs.nvidia.com/akam/13/pixel_6b113568?a=dD1lNzc5ZTcxYjBjOTJjYzExZTc4MDc1NmJmYjdmNGEyNDkwM2Y1MjdkJmpzPW9mZg==)