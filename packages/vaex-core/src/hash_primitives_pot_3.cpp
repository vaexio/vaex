#include "hash_primitives.cpp"

namespace vaex {
template <class T, class M>
static void init_hash(M m, std::string name) {
    init_hash_<T, M, hashmap_primitive>(m, name, "");
}

void init_hash_primitives_power_of_two_3(py::module &m) {
    init_hash<int16_t>(m, "int16");
    init_hash<uint16_t>(m, "uint16");
    init_hash<int8_t>(m, "int8");
}
} // namespace vaex
