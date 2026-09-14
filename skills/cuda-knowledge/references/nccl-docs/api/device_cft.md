# Device API - CFT

**Source:** https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_cft.html

---

# Device API - CFT[](#device-api-cft "Permalink to this heading")

## Compute Fabric Transport[](#compute-fabric-transport "Permalink to this heading")

Compute Fabric Transport (CFT) support is available starting with NCCL 2.31. CFT exposes CUDA fabric logical endpoints to device kernels so they can move data across a CFT-capable fabric using fabric instructions. NCCL provides the team, logical endpoint, transfer, reduction, and barrier helpers needed to use those endpoints from the Device API.

CFT is intended for systems where all participating ranks can create compatible CUDA fabric logical endpoints. Kernels that use the CFT helpers require CUDA Toolkit support for fabric PTX instructions and must be compiled for architectures that support those instructions.

## CFT Communicator Requirements[](#cft-communicator-requirements "Permalink to this heading")

Request CFT resources when creating the device communicator with [`ncclDevCommCreate()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_setup.html#c.ncclDevCommCreate "ncclDevCommCreate").

### `cftCaps`[](#cftcaps "Permalink to this heading")

> Bitmask of [`NCCL_CFT`](#c.NCCL_CFT "NCCL_CFT") and [`NCCL_CFT_MULTIMEM`](#c.NCCL_CFT_MULTIMEM "NCCL_CFT_MULTIMEM") values. If CFT resources are requested on a communicator where not all ranks support CFT, [`ncclDevCommCreate()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_setup.html#c.ncclDevCommCreate "ncclDevCommCreate") fails.

### `cftBarrierCount`[](#cftbarriercount "Permalink to this heading")

> Number of CFT barriers to allocate for [`ncclCftBarrierSession`](#_CPPv4I0E21ncclCftBarrierSession "ncclCftBarrierSession"). This should match the number of independently addressed barrier slots used by the kernel, commonly one per CTA with `blockIdx.x` as the barrier index.
    
    
    ncclDevComm devComm;
    ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    
    reqs.cftCaps = NCCL_CFT | NCCL_CFT_MULTIMEM;
    reqs.cftBarrierCount = nCTAs;
    
    NCCLCHECK(ncclDevCommCreate(comm, &reqs, &devComm));
    

Use [`NCCL_CFT`](#c.NCCL_CFT "NCCL_CFT") to request unicast CFT logical endpoints. Use [`NCCL_CFT_MULTIMEM`](#c.NCCL_CFT_MULTIMEM "NCCL_CFT_MULTIMEM") when the kernel also uses multicast CFT operations or multimem CFT barriers.

NCCL_CFT_NONE[](#c.NCCL_CFT_NONE "Permalink to this definition")  

    

No CFT capability is requested.

NCCL_CFT[](#c.NCCL_CFT "Permalink to this definition")  

    

Request unicast CFT logical endpoint support.

NCCL_CFT_MULTIMEM[](#c.NCCL_CFT_MULTIMEM "Permalink to this definition")  

    

Request multicast CFT logical endpoint support.

## CFT Teams[](#cft-teams "Permalink to this heading")

CFT operations may use `ncclTeam_t` and `ncclTeam` values to address peers.

ncclTeam_t ncclTeamCft([ncclComm_t](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclComm_t "ncclComm_t") comm, [ncclCftTeamMode_t](#c.ncclCftTeamMode_t "ncclCftTeamMode_t") mode)[](#c.ncclTeamCft "Permalink to this definition")  

    

Returns the host-side unicast CFT team containing ranks that are part of the CFT unicast group. _comm_ is the host-side communicator and _mode_ is a selector used to filter the subset of CFT unicast group ranks that are part of the team (useful to build hierarchical communication patterns).

ncclTeam_t ncclTeamCftMultimem([ncclComm_t](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclComm_t "ncclComm_t") comm)[](#c.ncclTeamCftMultimem "Permalink to this definition")  

    

Returns the host-side multicast CFT team containing all the ranks that are part of the CFT multicast group.

ncclTeam ncclTeamCft(ncclDevComm const &comm, ncclCftTeamMode_t mode)[](#_CPPv411ncclTeamCftRK11ncclDevComm17ncclCftTeamMode_t "Permalink to this definition")  

    

Returns the device-side unicast CFT team containing ranks that are part of the CFT unicast group. _comm_ is the device-side communicator and _mode_ is a selector used to filter the subset of CFT unicast group ranks that are part of the team (useful to build hierarchical communication patterns).

ncclTeam ncclTeamCftMultimem(ncclDevComm const &comm)[](#_CPPv419ncclTeamCftMultimemRK11ncclDevComm "Permalink to this definition")  

    

Returns the device-side multicast CFT team containing all the ranks that are part of the CFT multicast group.

type ncclCftTeamMode_t[](#c.ncclCftTeamMode_t "Permalink to this definition")  

    

Selects the CFT team layout returned by [`ncclTeamCft()`](#c.ncclTeamCft "ncclTeamCft").

NCCL_CFT_TEAM_FLAT[](#c.ncclCftTeamMode_t.NCCL_CFT_TEAM_FLAT "Permalink to this definition")  

    

Flat CFT team includes all the ranks that are part of the CFT unicast group.

NCCL_CFT_TEAM_HIER_MULTIMEM[](#c.ncclCftTeamMode_t.NCCL_CFT_TEAM_HIER_MULTIMEM "Permalink to this definition")  

    

Hierarchical CFT team includes ranks that are part of the CFT unicast group and share the same index across different multicast CFT groups.

NCCL_CFT_TEAM_HIER_LSA[](#c.ncclCftTeamMode_t.NCCL_CFT_TEAM_HIER_LSA "Permalink to this definition")  

    

Hierarchical CFT team includes ranks that are part of the CFT unicast group and share the same index across different LSA groups.

## Logical Endpoint Queries[](#logical-endpoint-queries "Permalink to this heading")

CFT data movement routines operate on a logical endpoint ID and an offset within that endpoint. NCCL provides host-side and device-side helpers for translating registered windows and peer ranks into those values.

[ncclResult_t](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclResult_t "ncclResult_t") ncclGetCftDeviceLeInfo([ncclWindow_t](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclWindow_t "ncclWindow_t") window, size_t offset, int peerCft, ncclTeam_t cftTeam, ncclCftLeId *leId, size_t *leOffset)[](#c.ncclGetCftDeviceLeInfo "Permalink to this definition")  

    

Host-side query for the logical endpoint _leId_ and _leOffset_ corresponding to _window_ , byte _offset_ , and _peerCft_ within _cftTeam_.

[ncclResult_t](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclResult_t "ncclResult_t") ncclGetPeerDeviceLeInfo([ncclWindow_t](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclWindow_t "ncclWindow_t") window, size_t offset, int peerWorld, ncclCftLeId *leId, size_t *leOffset)[](#c.ncclGetPeerDeviceLeInfo "Permalink to this definition")  

    

Host-side query for the logical endpoint _leId_ and _leOffset_ corresponding to _window_ , byte _offset_ and _peerWorld_ within the world team.

[ncclResult_t](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclResult_t "ncclResult_t") ncclGetMultimemDeviceLeInfo([ncclWindow_t](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclWindow_t "ncclWindow_t") window, size_t offset, ncclCftLeId *leId, size_t *leOffset)[](#c.ncclGetMultimemDeviceLeInfo "Permalink to this definition")  

    

Host-side query for the multicast logical endpoint _leId_ and _leOffset_ corresponding to _window_ and byte _offset_.

void ncclGetCftLeInfo(ncclWindow_t w, size_t offset, int peerCft, ncclTeam cftTeam, ncclDevComm const &comm, ncclCftLeId *leId, size_t *leOffset)[](#_CPPv416ncclGetCftLeInfo12ncclWindow_t6size_ti8ncclTeamRK11ncclDevCommP11ncclCftLeIdP6size_t "Permalink to this definition")  

    

Device-side query for the logical endpoint _leId_ and _leOffset_ corresponding to _window_ , byte _offset_ , _peerCft_ within _cftTeam_ and device _comm_.

void ncclGetPeerLeInfo(ncclWindow_t w, size_t offset, int peerWorld, ncclDevComm const &comm, ncclCftLeId *leId, size_t *leOffset)[](#_CPPv417ncclGetPeerLeInfo12ncclWindow_t6size_tiRK11ncclDevCommP11ncclCftLeIdP6size_t "Permalink to this definition")  

    

Device-side query for the logical endpoint _leId_ and _leOffset_ corresponding to _window_ , byte _offset_ , _peerWorld_ within the world team and device _comm_.

void ncclGetMultimemLeInfo(ncclWindow_t w, size_t offset, ncclDevComm const &comm, ncclCftLeId *leId, size_t *leOffset)[](#_CPPv421ncclGetMultimemLeInfo12ncclWindow_t6size_tRK11ncclDevCommP11ncclCftLeIdP6size_t "Permalink to this definition")  

    

Device-side query for the multicast logical endpoint _leId_ and _leOffset_ corresponding to _window_ , byte _offset_ and device _comm_.

Host-side CFT queries require the communicator to create CFT logical endpoints before the query is issued. Set `hostCftMode` in [`ncclConfig_t`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclConfig_t "ncclConfig_t") when creating the communicator if the application needs to query CFT endpoint information from host code before creating a CFT-enabled device communicator.

## CFT Operations[](#cft-operations "Permalink to this heading")

struct ncclCftSmem[](#_CPPv411ncclCftSmem "Permalink to this definition")  

    

A user-managed shared memory state object used by [`ncclCft`](#_CPPv4I0E7ncclCft "ncclCft") to track progress of outstanding CFT operations. The object can track a specific amount of in-flight data, limiting the number of outstanding CFT operations. Specifically, the object can track up to 16MB of non-fetching CFT operations (i.e., `put`, `red` and their multicast variants) and up to 1MB of fetching CFT operations (i.e., `get`, `pullred`).

template<typename Coop>  
class ncclCft[](#_CPPv4I0E7ncclCft "Permalink to this definition")  

    

A class encompassing major elements of CFT support.

ncclCft([Coop](#_CPPv4I0E7ncclCft "ncclCft::Coop") coop, [ncclCftSmem](#_CPPv411ncclCftSmem "ncclCftSmem") &cftSmem)[](#_CPPv4N7ncclCft7ncclCftE4CoopR11ncclCftSmem "Permalink to this definition")  

    

Initializes a new `ncclCft` object. _cftSmem_ is a user-managed shared memory state used by threads in _coop_ to make progress on fabric operations and to check for their completion.

void put(OpCoop coop, ncclCftLeId leId, size_t leOffset, void *smemSource, uint32_t bytes)[](#_CPPv4N7ncclCft3putE6OpCoop11ncclCftLeId6size_tPv8uint32_t "Permalink to this definition")  

    

Initiates an asynchronous transfer of _bytes_ bytes from the shared memory buffer referenced by _smemSource_ to the unicast logical endpoint referenced by _leId_ at offset _leOffset_.

_coop_ can include a subset of the threads in the cooperative group used to create the CFT object. Cooperative groups initiating fabric operations independently under the same CFT object share its state.

void putCpMask(OpCoop coop, ncclCftLeId leId, size_t leOffset, void *smemSource, uint32_t bytes, uint16_t cpMask)[](#_CPPv4N7ncclCft9putCpMaskE6OpCoop11ncclCftLeId6size_tPv8uint32_t8uint16_t "Permalink to this definition")  

    

Variant of [`ncclCft::put()`](#_CPPv4N7ncclCft3putE6OpCoop11ncclCftLeId6size_tPv8uint32_t "ncclCft::put") with an explicit copy mask. The copy mask is a 16-bit integer where bits correspond to the bytes of every 16-byte word being copied. A bit is set to 1 if the corresponding byte ought to be copied to the destination logical endpoint, or it is set to 0 otherwise.

void putMultimem(OpCoop coop, ncclCftLeId leId, size_t leOffset, void *smemSource, uint32_t bytes)[](#_CPPv4N7ncclCft11putMultimemE6OpCoop11ncclCftLeId6size_tPv8uint32_t "Permalink to this definition")  

    

Multicast variant of [`ncclCft::put()`](#_CPPv4N7ncclCft3putE6OpCoop11ncclCftLeId6size_tPv8uint32_t "ncclCft::put") where _leId_ references a logical endpoint for which the the [`NCCL_CFT_MULTIMEM`](#c.NCCL_CFT_MULTIMEM "NCCL_CFT_MULTIMEM") bit was set in the `cftCaps` bitmask at device communicator creation time.

void putMultimemCpMask(OpCoop coop, ncclCftLeId leId, size_t leOffset, void *smemSource, uint32_t bytes, uint16_t cpMask)[](#_CPPv4N7ncclCft17putMultimemCpMaskE6OpCoop11ncclCftLeId6size_tPv8uint32_t8uint16_t "Permalink to this definition")  

    

Multicast variant of [`ncclCft::put()`](#_CPPv4N7ncclCft3putE6OpCoop11ncclCftLeId6size_tPv8uint32_t "ncclCft::put") with an explicit copy mask.

void get(OpCoop coop, ncclCftLeId leId, size_t leOffset, void *smemDestination, uint32_t bytes)[](#_CPPv4N7ncclCft3getE6OpCoop11ncclCftLeId6size_tPv8uint32_t "Permalink to this definition")  

    

Initiates an asynchronous transfer of _bytes_ bytes from the unicast logical endpoint referenced by _leId_ at offset _leOffset_ to the shared memory buffer referenced by _smemDestination_.

_coop_ can include a subset of the threads in the cooperative group used to create the CFT object. Cooperative groups initiating fabric operations independently under the same CFT object share its state.

void red(OpCoop coop, ncclCftLeId leId, size_t leOffset, RedOp const &red, void *smemSource, uint32_t bytes)[](#_CPPv4N7ncclCft3redE6OpCoop11ncclCftLeId6size_tRK5RedOpPv8uint32_t "Permalink to this definition")  

    

Initiates an asynchronous reduction operation (see [Reduction Operations](#cft-reduction-operators) for reduction tags and data types) for _bytes_ bytes from the shared memory buffer referenced by _smemSource_ to the unicast logical endpoint referenced by _leId_ at offset _leOffset_.

_coop_ can include a subset of the threads in the cooperative group used to create the CFT object. Cooperative groups initiating fabric operations independently under the same CFT object share its state.

void redMultimem(OpCoop coop, ncclCftLeId leId, size_t leOffset, RedOp const &red, void *smemSource, uint32_t bytes)[](#_CPPv4N7ncclCft11redMultimemE6OpCoop11ncclCftLeId6size_tRK5RedOpPv8uint32_t "Permalink to this definition")  

    

Multicast reduction variant of [`ncclCft::red()`](#_CPPv4N7ncclCft3redE6OpCoop11ncclCftLeId6size_tRK5RedOpPv8uint32_t "ncclCft::red") where _leId_ references a logical endpoint for which the [`NCCL_CFT_MULTIMEM`](#c.NCCL_CFT_MULTIMEM "NCCL_CFT_MULTIMEM") bit was set in the `cftCaps` bitmask at device communicator creation time.

void pullRed(OpCoop coop, ncclCftLeId leId, size_t leOffset, RedOp const &red, void *smemDestination, uint32_t bytes)[](#_CPPv4N7ncclCft7pullRedE6OpCoop11ncclCftLeId6size_tRK5RedOpPv8uint32_t "Permalink to this definition")  

    

Initiates an asynchronous reduction operation (see [Reduction Operations](#cft-reduction-operators) for reduction tags and data types) for _bytes_ bytes from the multicast logical endpoint referenced by _leId_ at offset _leOffset_ to the shared memory buffer referenced by _smemDestination_. _leId_ references a logical endpoint for which the [`NCCL_CFT_MULTIMEM`](#c.NCCL_CFT_MULTIMEM "NCCL_CFT_MULTIMEM") bit was set in the `cftCaps` bitmask at device communicator creation time.

_coop_ must be ncclCoopWarp.

void submit(OpCoop coop)[](#_CPPv4N7ncclCft6submitE6OpCoop "Permalink to this definition")  

    

Submits previously initiated CFT operations for all the threads in _coop_ , allowing them to make forward progress. Every cooperative group (`OpCoop`) that initiated fabric operations must call submit before [`ncclCft::flushSmem()`](#_CPPv4N7ncclCft9flushSmemE6OpCoop "ncclCft::flushSmem") and [`ncclCft::flush()`](#_CPPv4N7ncclCft5flushE6OpCoopPbP8uint32_t "ncclCft::flush").

void flushSmem(OpCoop coop)[](#_CPPv4N7ncclCft9flushSmemE6OpCoop "Permalink to this definition")  

    

Makes all the threads in _coop_ wait for CFT operations that consume shared memory data. All the shared memory buffers that source data to outstanding fabric operations can be reused after the function returns. Users can call this function to wait for shared memory buffers to be consumed by previously initiated CFT operations before initiating new ones, and call [`ncclCft::flush()`](#_CPPv4N7ncclCft5flushE6OpCoopPbP8uint32_t "ncclCft::flush") only when they need to wait for the completion of all the outstanding CFT operations, e.g., because they reached the number of in-flight bytes that the CFT shared memory state object can track.

void flush(OpCoop coop, bool *hasReport = nullptr, uint32_t *report = nullptr)[](#_CPPv4N7ncclCft5flushE6OpCoopPbP8uint32_t "Permalink to this definition")  

    

Flushes outstanding CFT operations for all the threads in _coop_ and waits for their completion. When flush returns shared memory buffers are safe to reuse. _coop_ must include the threads of all cooperative groups that initiated fabric operations under the same CFT object. No other cooperative group can initiate fabric operations until flush has completed. If the operation succeeds _hasReport_ is set to false and _report_ is not modified. If the operation fails _hasReport_ is set to `true` and _report_ is set to an error code that can be decoded via the `cudaFabricOpErrorStatusGet/Count`.

`smemSource` and `smemDestination` pointers must be 16-byte aligned, and `bytes` must be a multiple of 16. CFT operates on shared memory; a typical kernel stages data through shared memory, issues one or more operations, then calls [`ncclCft::submit()`](#_CPPv4N7ncclCft6submitE6OpCoop "ncclCft::submit") and [`ncclCft::flush()`](#_CPPv4N7ncclCft5flushE6OpCoopPbP8uint32_t "ncclCft::flush") or [`ncclCft::flushSmem()`](#_CPPv4N7ncclCft9flushSmemE6OpCoop "ncclCft::flushSmem") as required by the reuse and ordering rules of the kernel.

## Reduction Operations[](#reduction-operations "Permalink to this heading")

Reduction fabric operations use operation tag types:

struct ncclCftOpSum[](#_CPPv412ncclCftOpSum "Permalink to this definition")  

    

struct ncclCftOpAnd[](#_CPPv412ncclCftOpAnd "Permalink to this definition")  

    

struct ncclCftOpXor[](#_CPPv412ncclCftOpXor "Permalink to this definition")  

    

struct ncclCftOpOr[](#_CPPv411ncclCftOpOr "Permalink to this definition")  

    

struct ncclCftOpMin[](#_CPPv412ncclCftOpMin "Permalink to this definition")  

    

struct ncclCftOpMax[](#_CPPv412ncclCftOpMax "Permalink to this definition")  

    

Refer to CFT PTX documentation for supported reductions and data types.

## CFT Barriers[](#cft-barriers "Permalink to this heading")

Applications request CFT barrier resources with `cftBarrierCount` in [`ncclDevCommRequirements`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_setup.html#c.ncclDevCommRequirements "ncclDevCommRequirements"), then use [`ncclCftBarrierSession`](#_CPPv4I0E21ncclCftBarrierSession "ncclCftBarrierSession") from device code. The barrier count should cover every barrier index used by the kernel.

template<typename Coop>  
class ncclCftBarrierSession[](#_CPPv4I0E21ncclCftBarrierSession "Permalink to this definition")  

    

A CFT-backed barrier session.

ncclCftBarrierSession([Coop](#_CPPv4I0E21ncclCftBarrierSession "ncclCftBarrierSession::Coop") coop, ncclDevComm const &comm, uint32_t index, bool multimem = false)[](#_CPPv4N21ncclCftBarrierSession21ncclCftBarrierSessionE4CoopRK11ncclDevComm8uint32_tb "Permalink to this definition")  

    

Initializes a new CFT barrier session. _coop_ represents a cooperative group (see [Thread Groups](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/deviceapi.html#devapi-coops)) of threads that synchronize throught the barrier. _comm_ is the device communicator for which barrier resources were requested. _index_ selects the barrier slot from the device communicator. _multimem_ can be set to `true` to select multicast CFT barrier resources (requires CFT barriers to be created with [`NCCL_CFT_MULTIMEM`](#c.NCCL_CFT_MULTIMEM "NCCL_CFT_MULTIMEM") capability).

void arrive([Coop](#_CPPv4I0E21ncclCftBarrierSession "ncclCftBarrierSession::Coop") coop, cuda::memory_order order, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") producer, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") consumer)[](#_CPPv4N21ncclCftBarrierSession6arriveE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType "Permalink to this definition")  

    

Signals arrival at the barrier. _order_ dictates the semantics used to order memory accesses from different proxies around the barrier. _producer_ indicates the type of proxy that stored the data into global memory. _consumer_ indicates the type of proxy that will be loading the _producer_ data from global memory.

void wait([Coop](#_CPPv4I0E21ncclCftBarrierSession "ncclCftBarrierSession::Coop") coop, cuda::memory_order order, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") producer, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") consumer)[](#_CPPv4N21ncclCftBarrierSession4waitE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType "Permalink to this definition")  

    

Waits for the barrier to complete. It can be used to establish a `happens-before` relationship between _producer_ and _consumer_ when _order_ complements the memory ordering semantics of the matching [`ncclCftBarrierSession::arrive()`](#_CPPv4N21ncclCftBarrierSession6arriveE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType "ncclCftBarrierSession::arrive").

void sync([Coop](#_CPPv4I0E21ncclCftBarrierSession "ncclCftBarrierSession::Coop") coop, cuda::memory_order order, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") producer, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") consumer)[](#_CPPv4N21ncclCftBarrierSession4syncE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType "Permalink to this definition")  

    

Combines [`ncclCftBarrierSession::arrive()`](#_CPPv4N21ncclCftBarrierSession6arriveE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType "ncclCftBarrierSession::arrive") and [`ncclCftBarrierSession::wait()`](#_CPPv4N21ncclCftBarrierSession4waitE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType "ncclCftBarrierSession::wait").

ncclResult_t wait([Coop](#_CPPv4I0E21ncclCftBarrierSession "ncclCftBarrierSession::Coop") coop, cuda::memory_order order, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") producer, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") consumer, uint64_t timeoutCycles)[](#_CPPv4N21ncclCftBarrierSession4waitE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType8uint64_t "Permalink to this definition")  

    

ncclResult_t sync([Coop](#_CPPv4I0E21ncclCftBarrierSession "ncclCftBarrierSession::Coop") coop, cuda::memory_order order, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") producer, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") consumer, uint64_t timeoutCycles)[](#_CPPv4N21ncclCftBarrierSession4syncE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType8uint64_t "Permalink to this definition")  

    

Timeout-returning variants of [`ncclCftBarrierSession::wait()`](#_CPPv4N21ncclCftBarrierSession4waitE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType "ncclCftBarrierSession::wait") and [`ncclCftBarrierSession::sync()`](#_CPPv4N21ncclCftBarrierSession4syncE4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType "ncclCftBarrierSession::sync").

void ncclMemFence(Coop coop, cuda::memory_order order, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") producer, [ncclMemProxyType](#_CPPv416ncclMemProxyType "ncclMemProxyType") consumer, [ncclMemFenceScope](#_CPPv417ncclMemFenceScope "ncclMemFenceScope") scope)[](#_CPPv412ncclMemFence4CoopN4cuda12memory_orderE16ncclMemProxyType16ncclMemProxyType17ncclMemFenceScope "Permalink to this definition")  

    

Issues a memory fence between producer and consumer proxy domains for the participating threads. _coop_ represents a cooperative group of threads which memory accesses are ordered around the fence. _order_ dictates the semantics used to order memory accesses from different proxies around the fence. _producer_ indicates the type of proxy that stored the data into memory. _consumer_ indicates the type of proxy that will be loading the _producer_ data from memory. _scope_ indicates the point of consistency for the memory accesses around the fence.

enum class ncclMemProxyType[](#_CPPv416ncclMemProxyType "Permalink to this definition")  

    

Describes which memory proxy produced or consumes memory around a CFT barrier or a fence.

enumerator Generic[](#_CPPv4N16ncclMemProxyType7GenericE "Permalink to this definition")  

    

Indicates that the method of memory access is the SM load/store unit.

enumerator Fabric[](#_CPPv4N16ncclMemProxyType6FabricE "Permalink to this definition")  

    

Indicates that the method of memory access is the fabric.

enum class ncclMemFenceScope[](#_CPPv417ncclMemFenceScope "Permalink to this definition")  

    

Describes the scope of a CFT memory fence.

enumerator Cta[](#_CPPv4N17ncclMemFenceScope3CtaE "Permalink to this definition")  

    

Indicates that the point of consistency for memory accesses is the SM shared memory.

enumerator Sys[](#_CPPv4N17ncclMemFenceScope3SysE "Permalink to this definition")  

    

Indicates that the point of consistency for memory accesses is the L2 cache.