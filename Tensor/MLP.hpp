#ifndef MLP_HPP
#define MLP_HPP
#include "micrograd.hpp"
#include <vector>
#include <iostream>

Tensor random_tensor(std::vector<int> shape);

class Module {
    public:
    virtual std::vector<Tensor> parameters() = 0;

    void zero_grad(){
        for(auto& p : parameters()){
            std::fill(p.grad().begin(),p.grad().end(),0.0);
        }
    }
};



class Layer : public Module{
public:
    Tensor w;
    Tensor b;
    bool nonlin;

    Layer(int nin, int nout, bool nonlin=true);
    Tensor forward(Tensor x);
    std::vector<Tensor> parameters();
};
class MLP : public Module{
    public : 
    std::vector<Layer> layers;
    MLP(int input_dim, std::vector<int> layer_sizes);
    Tensor forward(Tensor x);
    std::vector<Tensor> parameters();
};
#endif