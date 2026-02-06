#ifndef MLP_H
#define MLP_H

#include "micrograd.hpp"
#include <vector>


double random_double();
class Module {
public:
    
    virtual void zero_grad();
    virtual std::vector<Value> parameters() = 0;
    virtual ~Module() = default; 
};


class Neuron : public Module {
public:
    std::vector<Value> w;
    Value b;//whatever thing you did in your micrograd will take the values of the w and the b
    bool nonlin;

    Neuron(int nin, bool nonlin = true);
    Value operator()(const std::vector<Value>& x);
    std::vector<Value> parameters() override;
};

class Layer : public Module {
public:
    std::vector<Neuron> neurons;

    Layer(int nin, int nout, bool nonlin = true);
    std::vector<Value> operator()(const std::vector<Value>& x);
    std::vector<Value> parameters() override;
};

class MLP : public Module {
public:
    std::vector<Layer> layers;

    MLP(int nin, std::vector<int> nouts);
    std::vector<Value> operator()(const std::vector<Value>& x);
    std::vector<Value> parameters() override;
};

#endif