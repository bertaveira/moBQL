"""Build configuration options — matches `cuBQL/bvh.h::BuildConfig`."""


struct BuildMethod(TrivialRegisterPassable, Copyable):
    """Builder selector, matches `cuBQL::BuildConfig::BuildMethod`."""

    var value: Int
    comptime SPATIAL_MEDIAN = BuildMethod(0)
    comptime SAH = BuildMethod(1)
    comptime ELH = BuildMethod(2)

    @always_inline
    def __init__(out self, v: Int):
        self.value = v

    @always_inline
    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    @always_inline
    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value


struct BuildConfig(Copyable, Movable):
    """Configuration for BVH construction.

    Field semantics match `cuBQL::BuildConfig` (cuBQL/bvh.h:18-51):

    - `make_leaf_threshold`: below this size, always emit a leaf regardless of
      primitive layout. Default 1. A value of 0 means "leave it to the
      builder" (we treat as 1).
    - `max_allowed_leaf_size`: hard cap on leaf size — the builder must never
      emit a leaf larger than this. Default 1 << 15 (cuBQL's default), ceiling
      is 2^16 - 1 = 65535 since that's what the packed node bitfield can hold.
    - `build_method`: which GPU builder to run. Only SPATIAL_MEDIAN is wired
      today; SAH/ELH raise NotImplementedError at build time.

    `max_leaf_size` is kept as a deprecated alias for `make_leaf_threshold`
    so existing callers (tests/benchmarks/examples) compile unchanged.
    """

    var make_leaf_threshold: Int
    var max_allowed_leaf_size: Int
    var build_method: BuildMethod
    var use_sah: Bool  # deprecated; prefer build_method == SAH

    def __init__(out self):
        self.make_leaf_threshold = 1
        self.max_allowed_leaf_size = 1 << 15
        self.build_method = BuildMethod.SPATIAL_MEDIAN
        self.use_sah = False

    def __init__(
        out self,
        max_leaf_size: Int,
        use_sah: Bool = False,
    ):
        self.make_leaf_threshold = max_leaf_size
        self.max_allowed_leaf_size = 1 << 15
        self.build_method = (
            BuildMethod.SAH if use_sah else BuildMethod.SPATIAL_MEDIAN
        )
        self.use_sah = use_sah

    @always_inline
    def max_leaf_size(self) -> Int:
        """Deprecated alias for `make_leaf_threshold`."""
        return self.make_leaf_threshold

    def __init__(out self, *, copy: Self):
        self.make_leaf_threshold = copy.make_leaf_threshold
        self.max_allowed_leaf_size = copy.max_allowed_leaf_size
        self.build_method = copy.build_method
        self.use_sah = copy.use_sah

    def __init__(out self, *, deinit take: Self):
        self.make_leaf_threshold = take.make_leaf_threshold
        self.max_allowed_leaf_size = take.max_allowed_leaf_size
        self.build_method = take.build_method
        self.use_sah = take.use_sah
