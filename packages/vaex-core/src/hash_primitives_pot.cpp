#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace vaex {
void init_hash_primitives_power_of_two_1(py::module &m);
void init_hash_primitives_power_of_two_2(py::module &m);
void init_hash_primitives_power_of_two_3(py::module &m);
void init_hash_primitives_power_of_two_4(py::module &m);

void init_hash_primitives_power_of_two(py::module &m) {
    init_hash_primitives_power_of_two_1(m);
    init_hash_primitives_power_of_two_2(m);
    init_hash_primitives_power_of_two_3(m);
    init_hash_primitives_power_of_two_4(m);
}
} // namespace vaex
