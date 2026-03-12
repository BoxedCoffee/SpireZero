#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>

namespace py = pybind11;

class Simulator {
public:
    Simulator(std::string seed, std::string char_class, int ascension)
        : seed_(std::move(seed)), char_class_(std::move(char_class)), ascension_(ascension), step_count_(0) {}

    void step(int action_index) {
        (void)action_index;
        step_count_ += 1;
    }

    py::dict get_state_dict() const {
        py::dict d;
        d["screen_type"] = "NONE";
        d["seed"] = seed_;
        d["class"] = char_class_;
        d["ascension_level"] = ascension_;
        d["_stub_step"] = step_count_;
        return d;
    }

private:
    std::string seed_;
    std::string char_class_;
    int ascension_;
    int step_count_;
};

PYBIND11_MODULE(conquer_core, m) {
    m.doc() = "conquer_core pybind11 stub";

    py::class_<Simulator>(m, "Simulator")
        .def(py::init<std::string, std::string, int>(), py::arg("seed"), py::arg("char_class"), py::arg("ascension"))
        .def("step", &Simulator::step, py::arg("action_index"))
        .def("get_state_dict", &Simulator::get_state_dict);
}
