# Parameters

**Source:** https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/parameters.html

---

# Parameters[](#parameters "Permalink to this heading")

Read access to NCCL’s tunable parameters. See [Environment Variables](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) for the meaning of each parameter and how to set it.
    
    
    import nccl.core
    
    nccl.core.params["NCCL_DEBUG"]     # value of a single parameter
    list(nccl.core.params)             # every parameter name
    nccl.core.dump_params()            # print all parameters to stdout
    

## params[](#params "Permalink to this heading")

nccl.core.params[](#nccl.core.params "Permalink to this definition")
    

Read-only `Mapping` of NCCL parameter names to their current values, backed by [`ncclParamGetParameter()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/param.html#c.ncclParamGetParameter "ncclParamGetParameter") and [`ncclParamGetAllParameterKeys()`](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/param.html#c.ncclParamGetAllParameterKeys "ncclParamGetAllParameterKeys"). Values are returned as strings. Lookups are live: each access queries NCCL rather than a cached snapshot.

## dump_params[](#dump-params "Permalink to this heading")

nccl.core.dump_params() → None[](#nccl.core.dump_params "Permalink to this definition")
    

Print NCCL parameters to stdout. Set `NCCL_PARAM_DUMP_ALL=1` to include internal parameters.