#include <iostream>
#include "micrograd.hpp"

int main() {

    Value x(2.0);
    Value y(3.0);
    
    Value sum = x + y;
    Value z = sum.pow(2.0);

    z.backward();

    std::cout << "Result z: " << z << std::endl;
    std::cout << "Grad x: " << x.grad() << std::endl; //Should be 2*(x+y) = 10
    std::cout << "Grad y: " << y.grad() << std::endl; //Should be 2*(x+y) = 10

    return 0;
}