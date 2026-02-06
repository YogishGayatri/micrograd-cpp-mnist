#include "micrograd.hpp"
#include <iostream>
int main(){
    Tensor x({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    Tensor w({3, 2}, {0.1, 0.2, 0.1, 0.2, 0.1, 0.2});
    Tensor b({2}, {0.5, -0.5});

    Tensor dense = x.matmul(w); 
    Tensor logits = dense + b;
    Tensor out = logits.tanh();
    std::cout << "Output:\n";
    out.print(); // Should print 2x2 matrix results

    std::cout << "--- Backward Pass ---\n";
    out.backward();

    std::cout << "Gradients for Bias (Should be sum of rows):\n";
    b.print(); 

    std::cout << "Gradients for Weights (Should be mixed):\n";
    w.print();

    std::cout << "Gradients for Input Data:\n";
    x.print();

    return 0;

}