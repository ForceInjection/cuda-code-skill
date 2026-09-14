# Versions

**Source:** https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/nccl4py/versions.html

---

# Versions[](#versions "Permalink to this heading")

NCCL4Py exposes helpers to inspect the installed NCCL stack: `nccl4py` itself, the version of the NCCL headers its bindings were generated from, and the loaded `libnccl.so`.
    
    
    import nccl.core
    
    nccl.core.show_versions()      # human-readable block to stdout
    v = nccl.core.get_version()    # programmatic snapshot
    

## show_versions[](#show-versions "Permalink to this heading")

nccl.core.show_versions() → None[](#nccl.core.show_versions "Permalink to this definition")
    

Print nccl4py, binding, and loaded-libnccl version information.

## get_version[](#get-version "Permalink to this heading")

nccl.core.get_version() → [VersionInfo](#nccl.core.VersionInfo "nccl.core.utils.VersionInfo")[](#nccl.core.get_version "Permalink to this definition")
    

Return structured nccl4py, binding, and loaded-libnccl versions.

## VersionInfo[](#versioninfo "Permalink to this heading")

_class _nccl.core.VersionInfo(_nccl4py : [Version](https://packaging.pypa.io/en/stable/version.html#packaging.version.Version "\(in Packaging v26.3\)")_, _nccl_bindings : [Version](https://packaging.pypa.io/en/stable/version.html#packaging.version.Version "\(in Packaging v26.3\)")_, _libnccl : [LibraryInfo](#nccl.core.LibraryInfo "nccl.core.utils.LibraryInfo") | None_)[](#nccl.core.VersionInfo "Permalink to this definition")
    

Bases: `object`

Version snapshot of nccl4py, its bindings, and loaded libnccl.

nccl4py _: [Version](https://packaging.pypa.io/en/stable/version.html#packaging.version.Version "\(in Packaging v26.3\)")_[](#nccl.core.VersionInfo.nccl4py "Permalink to this definition")
    

nccl_bindings _: [Version](https://packaging.pypa.io/en/stable/version.html#packaging.version.Version "\(in Packaging v26.3\)")_[](#nccl.core.VersionInfo.nccl_bindings "Permalink to this definition")
    

libnccl _: [LibraryInfo](#nccl.core.LibraryInfo "nccl.core.utils.LibraryInfo") | None_[](#nccl.core.VersionInfo.libnccl "Permalink to this definition")
    

## LibraryInfo[](#libraryinfo "Permalink to this heading")

_class _nccl.core.LibraryInfo(_version : [Version](https://packaging.pypa.io/en/stable/version.html#packaging.version.Version "\(in Packaging v26.3\)")_, _cuda_variant : [Version](https://packaging.pypa.io/en/stable/version.html#packaging.version.Version "\(in Packaging v26.3\)") | None_, _path : Path | None_)[](#nccl.core.LibraryInfo "Permalink to this definition")
    

Bases: `object`

Version, CUDA build variant, and loaded path for libnccl.

version _: [Version](https://packaging.pypa.io/en/stable/version.html#packaging.version.Version "\(in Packaging v26.3\)")_[](#nccl.core.LibraryInfo.version "Permalink to this definition")
    

cuda_variant _: [Version](https://packaging.pypa.io/en/stable/version.html#packaging.version.Version "\(in Packaging v26.3\)") | None_[](#nccl.core.LibraryInfo.cuda_variant "Permalink to this definition")
    

path _: Path | None_[](#nccl.core.LibraryInfo.path "Permalink to this definition")