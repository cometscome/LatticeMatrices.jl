module LatticeMatricesCUDAExt

using CUDA
import JACC
import LatticeMatrices as LM
import LatticeMatrices: _backend_device_count, _prepare_mpi_host_buffer,
                        _select_backend_device!,
                        _mpi_device_buffer_supported, _mpi_device_kind,
                        _center_component_threads

_backend_device_count(::Val{:cuda}) = length(CUDA.devices())

function _select_backend_device!(::Val{:cuda}, device_ordinal::Integer)
    CUDA.device!(device_ordinal - 1)
    return nothing
end

# Register the existing Julia Array with CUDA instead of changing its public
# type. Host-staged MPI then avoids CUDA's additional pageable-memory bounce.
_prepare_mpi_host_buffer(::CUDA.CuArray, buffer::Array) = CUDA.pin(buffer)

_mpi_device_buffer_supported(::CUDA.CuArray) = true
_mpi_device_kind(::CUDA.CuArray) = :cuda

_center_component_threads(::CUDA.CuArray) = true

# Keep the workspace local to a solve. In particular, concurrent solves must
# never share a reduction buffer or inherit another task's CUDA stream.
struct _WilsonCG{R}
    reducer::R
    blocking::Bool
end

function LM._cg_ops(::LM.DdagDOp{<:LM.WilsonDiracOperator4D},
        x::T, b::T, r::T, p::T, Ap::T) where {T<:LM.LatticeMatrix{4,ComplexF64,<:Any,3,4,1}}
    LM.layout_storage(x) isa CUDA.CuArray || return nothing
    # The cached reduction range must be valid for all five fields.
    x.PN == b.PN == r.PN == p.PN == Ap.PN || return nothing
    isdefined(JACC, :reducer) && isdefined(JACC, :get_result) || return nothing
    hasmethod(CUDA.synchronize, Tuple{}, (:blocking,)) || return nothing

    # A cooperative CUDA wait can hand off to a worker that cannot run until
    # the same CPU is rescheduled. Check the current affinity once per solve.
    blocking = Sys.islinux() && ccall(:uv_available_parallelism, Cuint, ()) == 1
    reducer = JACC.reducer(; range=prod(x.PN), init=zero(ComplexF64), op=+, sync=false)
    return _WilsonCG(reducer, blocking)
end

function LM._cg_axpby!(::_WilsonCG, a, x, b, y)
    spec = JACC.launch_spec(sync=false)
    if LM.lattice_layout(y) isa LM._PackedLayout
        return LM._packed_update!(a, x, b, y, spec)
    end
    LM._parallel_for_mutating!(y, spec, prod(y.PN),
        LM.kernel_D_axpby!, a, x.A, b, y.A, Val(3), Val(4), Val(1), y.indexer)
end

function LM._cg_dot(ops::_WilsonCG, x, y)
    ops.reducer(LM.kernel_dot_D, x.A, y.A, x.indexer, Val(3), Val(4), Val(1))
    CUDA.synchronize(ops.reducer.stream; blocking=ops.blocking)
    return LM._allreduce_sum(JACC.get_result(ops.reducer), x.comm)
end

end
