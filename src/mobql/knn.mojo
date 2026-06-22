"""kNN helpers — `Candidate`, `Result`, `insert_linear`.

Direct port of `cuBQL/queries/common/knn.h`. The sorted-array linear-insert
pattern replaces moBQL's earlier max-heap approach so that:
1. kNN results are returned in ascending order by distance (no extra sort).
2. The candidate buffer stays small enough to live in thread registers
   (`InlineArray[Candidate, K_MAX]`) on GPU — matches cuBQL's stack-allocated
   `Candidate cands[K]` pattern in `bench_cubql.cu`.
"""


comptime F32 = DType.float32


struct Candidate(Copyable, Movable):
    """One candidate neighbor: primitive id + squared distance to the query."""

    var prim_id: UInt32
    var sqr_dist: Scalar[F32]

    def __init__(out self):
        self.prim_id = UInt32(0)
        self.sqr_dist = Scalar[F32](0)

    def __init__(out self, prim_id: UInt32, sqr_dist: Scalar[F32]):
        self.prim_id = prim_id
        self.sqr_dist = sqr_dist

    def __init__(out self, *, copy: Self):
        self.prim_id = copy.prim_id
        self.sqr_dist = copy.sqr_dist

    def __init__(out self, *, deinit take: Self):
        self.prim_id = take.prim_id
        self.sqr_dist = take.sqr_dist


struct KNNState(Copyable, Movable):
    """Running kNN state — number of candidates kept and current cull radius.

    Matches cuBQL `knn::Result { numFound, sqrDistMax }` (queries/common/knn.h).
    `sqr_dist_max` is the threshold below which an incoming candidate will be
    inserted (equal to the farthest-kept candidate's distance when full, or
    the caller-supplied initial bound when still filling).
    """

    var num_found: Int
    var sqr_dist_max: Scalar[F32]

    def __init__(out self):
        self.num_found = 0
        self.sqr_dist_max = Scalar[F32](0)

    def __init__(out self, num_found: Int, sqr_dist_max: Scalar[F32]):
        self.num_found = num_found
        self.sqr_dist_max = sqr_dist_max

    def __init__(out self, *, copy: Self):
        self.num_found = copy.num_found
        self.sqr_dist_max = copy.sqr_dist_max

    def __init__(out self, *, deinit take: Self):
        self.num_found = take.num_found
        self.sqr_dist_max = take.sqr_dist_max
