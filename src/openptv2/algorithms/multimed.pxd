# Cython declaration file for multimed.py
# Exposes C-level (nogil) helpers for cimport by other modules.

cdef double _mmlut_lookup_core(
    double tx,
    double ty,
    double tz,
    int mmlut_nr,
    int mmlut_nz,
    double mmlut_rw,
    double[:] mmlut_data,
) noexcept nogil

cdef double _multimed_r_nlay_glassframe(
    double r,
    double z,
    double ext_t_z0,
    double mm_n1,
    double mm_n3,
    double[:] mm_n2,
    double[:] mm_d,
    int mm_nlay,
) noexcept nogil
