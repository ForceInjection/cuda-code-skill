# Device Communicator Setup

**Source:** https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/device_setup.html

---

# Device Communicator Setup[](#device-communicator-setup "Permalink to this heading")

Host-side methods and resources for creating an NCCL device communicator. The device-side communication primitives themselves are available only from CUDA kernels and are documented under the C device API ([Device API](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device.html)); this page covers what the Python (host) side exposes for bootstrapping them. The configuration object passed to [`Communicator.create_dev_comm()`](#nccl.core.Communicator.create_dev_comm "nccl.core.Communicator.create_dev_comm") is documented in [Configuration](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/configuration.html).

## create_dev_comm[](#create-dev-comm "Permalink to this heading")

Communicator.create_dev_comm(_requirements : [NCCLDevCommRequirements](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/configuration.html#nccl.core.NCCLDevCommRequirements "nccl.core.communicator.NCCLDevCommRequirements") | None = None_) → [DevCommResource](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource "nccl.core.resources.DevCommResource")[](#nccl.core.Communicator.create_dev_comm "Permalink to this definition")
    

Creates a device communicator for device-side NCCL operations.

This is a collective call: every rank in the communicator must participate. When called inside a group, the result may not be filled in until the group completes.

Device communicators enable direct GPU kernel access to NCCL communication primitives. Multiple device communicators can be created from one host communicator. The returned [`DevCommResource`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource "nccl.core.DevCommResource") is tracked by the communicator and may be released explicitly via its [`close()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource.close "nccl.core.DevCommResource.close") method, or automatically when the communicator is destroyed or aborted. Access the device communicator pointer via [`DevCommResource.ptr`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource.ptr "nccl.core.DevCommResource.ptr") or `resource.dev_comm.ptr`.

Parameters:
    

**requirements** – Configuration for device communicator resource allocation. If `None`, a default [`NCCLDevCommRequirements`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/configuration.html#nccl.core.NCCLDevCommRequirements "nccl.core.NCCLDevCommRequirements") is used. Defaults to `None`.

Returns:
    

[`DevCommResource`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/resources.html#nccl.core.DevCommResource "nccl.core.DevCommResource") for the device communicator.

Raises:
    

[**NcclInvalid**](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/types.html#nccl.core.NcclInvalid "nccl.core.NcclInvalid") – If the communicator is not initialized.

See also

[`ncclDevCommCreate()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_setup.html#c.ncclDevCommCreate "ncclDevCommCreate")

## GIN type enums[](#gin-type-enums "Permalink to this heading")

GPU-Initiated Networking (GIN) enums describing what device-side network transport is available on a communicator and which connection topology the user requires.

### NcclGinType[](#ncclgintype "Permalink to this heading")

_class _nccl.core.NcclGinType(_* values_)[](#nccl.core.NcclGinType "Permalink to this definition")
    

Bases: `IntEnum`

GIN transport type, mirroring [`ncclGinType_t`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_setup.html#c.ncclGinType_t "ncclGinType_t").

Reported by [`Communicator.gin_type`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/class.html#nccl.core.Communicator.gin_type "nccl.core.Communicator.gin_type") and [`Communicator.railed_gin_type`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/communicator/class.html#nccl.core.Communicator.railed_gin_type "nccl.core.Communicator.railed_gin_type") to indicate which device-side network transport, if any, is available on the communicator.

NONE _ = 0_[](#nccl.core.NcclGinType.NONE "Permalink to this definition")
    

PROXY _ = 2_[](#nccl.core.NcclGinType.PROXY "Permalink to this definition")
    

GDAKI _ = 3_[](#nccl.core.NcclGinType.GDAKI "Permalink to this definition")
    

GPI _ = 4_[](#nccl.core.NcclGinType.GPI "Permalink to this definition")
    

### NcclGinConnectionType[](#ncclginconnectiontype "Permalink to this heading")

_class _nccl.core.NcclGinConnectionType(_* values_)[](#nccl.core.NcclGinConnectionType "Permalink to this definition")
    

Bases: `IntEnum`

GIN connection topology, mirroring [`ncclGinConnectionType_t`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/device_setup.html#c.ncclGinConnectionType_t "ncclGinConnectionType_t").

Set on the `gin_connection_type` field of [`NCCLDevCommRequirements`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/configuration.html#nccl.core.NCCLDevCommRequirements "nccl.core.NCCLDevCommRequirements") before calling [`Communicator.create_dev_comm()`](#nccl.core.Communicator.create_dev_comm "nccl.core.Communicator.create_dev_comm") to declare which peers must be reachable via GIN from device code.

NONE _ = 0_[](#nccl.core.NcclGinConnectionType.NONE "Permalink to this definition")
    

FULL _ = 1_[](#nccl.core.NcclGinConnectionType.FULL "Permalink to this definition")
    

RAIL _ = 2_[](#nccl.core.NcclGinConnectionType.RAIL "Permalink to this definition")