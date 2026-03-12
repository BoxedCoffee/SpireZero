#include <ostream>

#include <game/GameContext.h>

namespace sts {

std::ostream& operator<<(std::ostream& os, const GameContext&) {
    return os;
}

}
