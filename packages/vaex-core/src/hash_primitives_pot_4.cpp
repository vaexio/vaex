#include "hash_primitives.cpp"

namespace vaex {
template <class T, class M>
static void init_hash(M m, std::string name) {
    init_hash_<T, M, hashmap_primitive>(m, name, "");
}

void init_hash_primitives_power_of_two_4(py::module &m) {
    init_hash<uint8_t>(m, "uint8");
    init_hash<bool>(m, "bool");
}
} // namespace vaex
