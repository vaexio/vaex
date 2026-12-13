#include "hash_primitives.cpp"

namespace vaex {
template <class T, class M>
static void init_hash(M m, std::string name) {
    init_hash_<T, M, hashmap_primitive>(m, name, "");
}

void init_hash_primitives_power_of_two_1(py::module &m) {
    init_hash<int64_t>(m, "int64");
    init_hash<uint64_t>(m, "uint64");
    init_hash<double>(m, "float64");
}
} // namespace vaex
