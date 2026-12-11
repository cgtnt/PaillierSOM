#ifndef PAILLIERSOM_LOGGING_H
#define PAILLIERSOM_LOGGING_H

#include <string_view>
#include <iostream>

namespace logging
{
inline void error(std::string_view msg)
{
    std::cerr << "[ERROR] " << msg << std::endl;
}

inline void info(std::string_view msg)
{
    std::cout << "[INFO] " << msg << std::endl;
}

inline void debug(std::string_view msg)
{
#ifdef DEBUG
    std::cout << "[DEBUG] " << msg << std::endl;
#endif
}
}

#endif // PAILLIERSOM_LOGGING_H
