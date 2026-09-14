# Configuration

**Source:** https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/configuration.html

---

# Configuration[](#configuration "Permalink to this heading")

Configuration objects passed to communicator creation methods, plus the flag enums they consume.

## NCCLConfig[](#ncclconfig "Permalink to this heading")

Used by [`Communicator.init()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/lifecycle.html#nccl.core.Communicator.init "nccl.core.Communicator.init"), [`Communicator.initialize()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/lifecycle.html#nccl.core.Communicator.initialize "nccl.core.Communicator.initialize"), [`Communicator.split()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/lifecycle.html#nccl.core.Communicator.split "nccl.core.Communicator.split"), [`Communicator.shrink()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/lifecycle.html#nccl.core.Communicator.shrink "nccl.core.Communicator.shrink"), and [`Communicator.grow()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/lifecycle.html#nccl.core.Communicator.grow "nccl.core.Communicator.grow"). Fields left unset (`None`) remain at NCCL’s internal default; values are validated by the C library when the config is consumed.

_class _nccl.core.NCCLConfig(_*_ , _blocking : bool | None = None_, _cga_cluster_size : int | None = None_, _min_ctas : int | None = None_, _max_ctas : int | None = None_, _net_name : str | None = None_, _split_share : bool | None = None_, _traffic_class : int | None = None_, _comm_name : str | None = None_, _collnet_enable : bool | None = None_, _cta_policy : [CTAPolicy](#nccl.core.CTAPolicy "nccl.core.constants.CTAPolicy") | None = None_, _shrink_share : bool | None = None_, _nvls_ctas : int | None = None_, _n_channels_per_net_peer : int | None = None_, _nvlink_centric_sched : bool | None = None_, _graph_usage_mode : int | None = None_, _num_rma_ctx : int | None = None_, _max_p2p_peers : int | None = None_, _graph_stream_ordering : int | None = None_)[](#nccl.core.NCCLConfig "Permalink to this definition")
    

Bases: `LowppSpec`

NCCL configuration for communicator initialization.

Provides configuration options for NCCL communicators, allowing fine-tuning of performance and behavior characteristics. Fields not set in the constructor remain at NCCL’s internal default; values are validated by the C library when the config is consumed.

See also

[`ncclConfig_t`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/types.html#c.ncclConfig_t "ncclConfig_t") for the description of each field.

blocking _: bool | None_ _ = None_[](#nccl.core.NCCLConfig.blocking "Permalink to this definition")
    

cga_cluster_size _: int | None_ _ = None_[](#nccl.core.NCCLConfig.cga_cluster_size "Permalink to this definition")
    

collnet_enable _: bool | None_ _ = None_[](#nccl.core.NCCLConfig.collnet_enable "Permalink to this definition")
    

comm_name _: str | None_ _ = None_[](#nccl.core.NCCLConfig.comm_name "Permalink to this definition")
    

cta_policy _: [CTAPolicy](#nccl.core.CTAPolicy "nccl.core.constants.CTAPolicy") | None_ _ = None_[](#nccl.core.NCCLConfig.cta_policy "Permalink to this definition")
    

graph_stream_ordering _: int | None_ _ = None_[](#nccl.core.NCCLConfig.graph_stream_ordering "Permalink to this definition")
    

graph_usage_mode _: int | None_ _ = None_[](#nccl.core.NCCLConfig.graph_usage_mode "Permalink to this definition")
    

max_ctas _: int | None_ _ = None_[](#nccl.core.NCCLConfig.max_ctas "Permalink to this definition")
    

max_p2p_peers _: int | None_ _ = None_[](#nccl.core.NCCLConfig.max_p2p_peers "Permalink to this definition")
    

min_ctas _: int | None_ _ = None_[](#nccl.core.NCCLConfig.min_ctas "Permalink to this definition")
    

n_channels_per_net_peer _: int | None_ _ = None_[](#nccl.core.NCCLConfig.n_channels_per_net_peer "Permalink to this definition")
    

net_name _: str | None_ _ = None_[](#nccl.core.NCCLConfig.net_name "Permalink to this definition")
    

num_rma_ctx _: int | None_ _ = None_[](#nccl.core.NCCLConfig.num_rma_ctx "Permalink to this definition")
    

nvlink_centric_sched _: bool | None_ _ = None_[](#nccl.core.NCCLConfig.nvlink_centric_sched "Permalink to this definition")
    

nvls_ctas _: int | None_ _ = None_[](#nccl.core.NCCLConfig.nvls_ctas "Permalink to this definition")
    

shrink_share _: bool | None_ _ = None_[](#nccl.core.NCCLConfig.shrink_share "Permalink to this definition")
    

split_share _: bool | None_ _ = None_[](#nccl.core.NCCLConfig.split_share "Permalink to this definition")
    

traffic_class _: int | None_ _ = None_[](#nccl.core.NCCLConfig.traffic_class "Permalink to this definition")
    

## CTAPolicy[](#ctapolicy "Permalink to this heading")

_class _nccl.core.CTAPolicy(_* values_)[](#nccl.core.CTAPolicy "Permalink to this definition")
    

Bases: `IntFlag`

NCCL performance policy for CTA scheduling, used by [`NCCLConfig.cta_policy`](#nccl.core.NCCLConfig.cta_policy "nccl.core.NCCLConfig.cta_policy").

DEFAULT _ = 0_[](#nccl.core.CTAPolicy.DEFAULT "Permalink to this definition")
    

EFFICIENCY _ = 1_[](#nccl.core.CTAPolicy.EFFICIENCY "Permalink to this definition")
    

ZERO _ = 2_[](#nccl.core.CTAPolicy.ZERO "Permalink to this definition")
    

## NCCLDevCommRequirements[](#nccldevcommrequirements "Permalink to this heading")

Used by [`Communicator.create_dev_comm()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/device_setup.html#nccl.core.Communicator.create_dev_comm "nccl.core.Communicator.create_dev_comm"). Fields left unset (`None`) remain at NCCL’s internal default.

_class _nccl.core.NCCLDevCommRequirements(_*_ , _lsa_multimem : bool | None = None_, _barrier_count : int | None = None_, _lsa_barrier_count : int | None = None_, _rail_gin_barrier_count : int | None = None_, _lsa_ll_a2a_block_count : int | None = None_, _lsa_ll_a2a_slot_count : int | None = None_, _gin_force_enable : bool | None = None_, _gin_context_count : int | None = None_, _gin_signal_count : int | None = None_, _gin_counter_count : int | None = None_, _gin_connection_type : [NcclGinConnectionType](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/device_setup.html#nccl.core.NcclGinConnectionType "nccl.core.typing.NcclGinConnectionType") | None = None_, _gin_exclusive_contexts : bool | None = None_, _gin_queue_depth : int | None = None_, _gin_traffic_class : int | None = None_, _world_gin_barrier_count : int | None = None_, _gin_strong_signals_required : bool | None = None_, _gin_va_signals_required : bool | None = None_, _teams : tuple[[TeamRequirement](#nccl.core.TeamRequirement "nccl.core.communicator.TeamRequirement"), ...] = ()_, _resources : tuple[[LsaBarrierRequirement](#nccl.core.LsaBarrierRequirement "nccl.core.communicator.LsaBarrierRequirement") | [GinBarrierRequirement](#nccl.core.GinBarrierRequirement "nccl.core.communicator.GinBarrierRequirement") | [LLA2ARequirement](#nccl.core.LLA2ARequirement "nccl.core.communicator.LLA2ARequirement"), ...] = ()_)[](#nccl.core.NCCLDevCommRequirements "Permalink to this definition")
    

Bases: `LowppSpec`

NCCL device communicator requirements configuration.

This is a reusable high-level Python request consumed by [`Communicator.create_dev_comm()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/device_setup.html#nccl.core.Communicator.create_dev_comm "nccl.core.Communicator.create_dev_comm"). Per-team requirements are declared through the [`teams`](#nccl.core.NCCLDevCommRequirements.teams "nccl.core.NCCLDevCommRequirements.teams") tuple. Each call snapshots the request into independent low-level `ncclDevCommRequirements_t` and linked `ncclTeamRequirements_t` storage, including separate multimem output handles. NCCL copies the requirements and linked-list nodes before the call returns; the resulting [`DevCommResource`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource "nccl.core.DevCommResource") retains the storage referenced by each `outMultimemHandle`. This object may therefore be changed between calls without affecting device communicators that were already created. Do not mutate it concurrently with [`Communicator.create_dev_comm()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/device_setup.html#nccl.core.Communicator.create_dev_comm "nccl.core.Communicator.create_dev_comm").

See also

[`ncclDevCommRequirements`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_setup.html#c.ncclDevCommRequirements "ncclDevCommRequirements") for the description of each field.

barrier_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.barrier_count "Permalink to this definition")
    

gin_connection_type _: [NcclGinConnectionType](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/device_setup.html#nccl.core.NcclGinConnectionType "nccl.core.typing.NcclGinConnectionType") | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_connection_type "Permalink to this definition")
    

gin_context_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_context_count "Permalink to this definition")
    

gin_counter_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_counter_count "Permalink to this definition")
    

gin_exclusive_contexts _: bool | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_exclusive_contexts "Permalink to this definition")
    

gin_force_enable _: bool | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_force_enable "Permalink to this definition")
    

gin_queue_depth _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_queue_depth "Permalink to this definition")
    

gin_signal_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_signal_count "Permalink to this definition")
    

gin_strong_signals_required _: bool | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_strong_signals_required "Permalink to this definition")
    

gin_traffic_class _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_traffic_class "Permalink to this definition")
    

gin_va_signals_required _: bool | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.gin_va_signals_required "Permalink to this definition")
    

lsa_barrier_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.lsa_barrier_count "Permalink to this definition")
    

lsa_ll_a2a_block_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.lsa_ll_a2a_block_count "Permalink to this definition")
    

lsa_ll_a2a_slot_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.lsa_ll_a2a_slot_count "Permalink to this definition")
    

lsa_multimem _: bool | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.lsa_multimem "Permalink to this definition")
    

rail_gin_barrier_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.rail_gin_barrier_count "Permalink to this definition")
    

resources _: tuple[[LsaBarrierRequirement](#nccl.core.LsaBarrierRequirement "nccl.core.communicator.LsaBarrierRequirement") | [GinBarrierRequirement](#nccl.core.GinBarrierRequirement "nccl.core.communicator.GinBarrierRequirement") | [LLA2ARequirement](#nccl.core.LLA2ARequirement "nccl.core.communicator.LLA2ARequirement"), ...]__ = ()_[](#nccl.core.NCCLDevCommRequirements.resources "Permalink to this definition")
    

teams _: tuple[[TeamRequirement](#nccl.core.TeamRequirement "nccl.core.communicator.TeamRequirement"), ...]__ = ()_[](#nccl.core.NCCLDevCommRequirements.teams "Permalink to this definition")
    

world_gin_barrier_count _: int | None_ _ = None_[](#nccl.core.NCCLDevCommRequirements.world_gin_barrier_count "Permalink to this definition")
    

## Requirement entries[](#requirement-entries "Permalink to this heading")

The element types of [`NCCLDevCommRequirements.teams`](#nccl.core.NCCLDevCommRequirements.teams "nccl.core.NCCLDevCommRequirements.teams") and [`NCCLDevCommRequirements.resources`](#nccl.core.NCCLDevCommRequirements.resources "nccl.core.NCCLDevCommRequirements.resources").

### TeamRequirement[](#teamrequirement "Permalink to this heading")

_class _nccl.core.TeamRequirement(_team : [NCCLTeam](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/types.html#nccl.core.NCCLTeam "nccl.core.team.NCCLTeam")_, _multimem : bool = False_)[](#nccl.core.TeamRequirement "Permalink to this definition")
    

Bases: `object`

A per-team requirement for device communicator creation.

Pass a tuple of these as [`NCCLDevCommRequirements.teams`](#nccl.core.NCCLDevCommRequirements.teams "nccl.core.NCCLDevCommRequirements.teams"). When `multimem` is True, NCCL allocates a multicast handle for the team, retrievable afterwards via [`multimem_handle()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource.multimem_handle "nccl.core.DevCommResource.multimem_handle").

multimem _: bool_ _ = False_[](#nccl.core.TeamRequirement.multimem "Permalink to this definition")
    

team _: [NCCLTeam](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/types.html#nccl.core.NCCLTeam "nccl.core.team.NCCLTeam")_[](#nccl.core.TeamRequirement.team "Permalink to this definition")
    

### LsaBarrierRequirement[](#lsabarrierrequirement "Permalink to this heading")

_class _nccl.core.LsaBarrierRequirement(_team : [NCCLTeam](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/types.html#nccl.core.NCCLTeam "nccl.core.team.NCCLTeam")_, _n_barriers : int_)[](#nccl.core.LsaBarrierRequirement "Permalink to this definition")
    

Bases: `object`

Requests an LSA barrier resource on `team` with `n_barriers` barriers.

Add to [`NCCLDevCommRequirements.resources`](#nccl.core.NCCLDevCommRequirements.resources "nccl.core.NCCLDevCommRequirements.resources"); the finalized [`LsaBarrierHandle`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.LsaBarrierHandle "nccl.core.LsaBarrierHandle") is returned in [`resource_handles`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource.resource_handles "nccl.core.DevCommResource.resource_handles").

team _: [NCCLTeam](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/types.html#nccl.core.NCCLTeam "nccl.core.team.NCCLTeam")_[](#nccl.core.LsaBarrierRequirement.team "Permalink to this definition")
    

n_barriers _: int_[](#nccl.core.LsaBarrierRequirement.n_barriers "Permalink to this definition")
    

### GinBarrierRequirement[](#ginbarrierrequirement "Permalink to this heading")

_class _nccl.core.GinBarrierRequirement(_team : [NCCLTeam](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/types.html#nccl.core.NCCLTeam "nccl.core.team.NCCLTeam")_, _n_barriers : int_)[](#nccl.core.GinBarrierRequirement "Permalink to this definition")
    

Bases: `object`

Requests a GIN barrier resource on `team` with `n_barriers` barriers.

Add to [`NCCLDevCommRequirements.resources`](#nccl.core.NCCLDevCommRequirements.resources "nccl.core.NCCLDevCommRequirements.resources"); the finalized [`GinBarrierHandle`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.GinBarrierHandle "nccl.core.GinBarrierHandle") is returned in [`resource_handles`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource.resource_handles "nccl.core.DevCommResource.resource_handles").

team _: [NCCLTeam](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/types.html#nccl.core.NCCLTeam "nccl.core.team.NCCLTeam")_[](#nccl.core.GinBarrierRequirement.team "Permalink to this definition")
    

n_barriers _: int_[](#nccl.core.GinBarrierRequirement.n_barriers "Permalink to this definition")
    

### LLA2ARequirement[](#lla2arequirement "Permalink to this heading")

_class _nccl.core.LLA2ARequirement(_n_blocks : int_, _max_elements : int_, _max_element_size : int_)[](#nccl.core.LLA2ARequirement "Permalink to this definition")
    

Bases: `object`

Requests a low-latency all-to-all resource with `n_blocks` blocks, sized to hold up to `max_elements` elements of at most `max_element_size` bytes each.

Add to [`NCCLDevCommRequirements.resources`](#nccl.core.NCCLDevCommRequirements.resources "nccl.core.NCCLDevCommRequirements.resources"); the finalized [`LLA2AHandle`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.LLA2AHandle "nccl.core.LLA2AHandle") is returned in [`resource_handles`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource.resource_handles "nccl.core.DevCommResource.resource_handles").

n_blocks _: int_[](#nccl.core.LLA2ARequirement.n_blocks "Permalink to this definition")
    

max_elements _: int_[](#nccl.core.LLA2ARequirement.max_elements "Permalink to this definition")
    

max_element_size _: int_[](#nccl.core.LLA2ARequirement.max_element_size "Permalink to this definition")