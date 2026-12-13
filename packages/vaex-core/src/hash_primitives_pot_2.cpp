#include "hash_primitives.cpp"

namespace vaex {
template <class T, class M>
static void init_hash(M m, std::string name) {
    init_hash_<T, M, hashmap_primitive>(m, name, "");
}

void init_hash_primitives_power_of_two_2(py::module &m) {
    init_hash<int32_t>(m, "int32");
    init_hash<uint32_t>(m, "uint32");
    init_hash<float>(m, "float32");
}
} // namespace vaex
