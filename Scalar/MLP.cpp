#include <random>
#include "micrograd.hpp"
#include "MLP.hpp"

double random_double() {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_real_distribution<> dis(-1.0,1.0);
    return dis(gen);
}

void  Module :: zero_grad(){
        for (Value& p : parameters()){
            p.set_grad(0.0);
        }
};
Neuron :: Neuron(int nin, bool nonlin) : b(0.0), nonlin(nonlin){
        for (int i=0;i<nin;i++){
            w.emplace_back(random_double());
        }
};

Value Neuron :: operator()(const std::vector<Value>& x){
        Value act = b;
        for (size_t i = 0; i < w.size(); ++i){
            act = act  + (w[i] * x[i]);
            //    this + other(this * other) thats how it happens
        }
        return nonlin ? act.tanh() : act;
}

std::vector<Value> Neuron :: parameters() {
        std::vector<Value> params = w;
        params.push_back(b); //only w and b not x
        return params;
}

Layer :: Layer(int nin, int nout, bool nonlin){
        for (int i = 0 ; i< nout;i++){
            neurons.emplace_back(Neuron(nin, nonlin));
        }
    }

    std::vector<Value> Layer:: operator() (const std::vector<Value>& x){
        std::vector<Value> outs;
        for (auto & n: neurons){
            outs.push_back(n(x));
        }
        return outs;
    }

    std::vector<Value> Layer :: parameters() {
        std::vector<Value> params;
        for (auto & n : neurons){
            auto n_params = n.parameters();
            params.insert(params.end(), n_params.begin(), n_params.end());
        }
        return params;
    }
MLP::MLP(int nin, std::vector<int> nouts){
        std::vector<int> sz = nouts;
        sz.insert(sz.begin(), nin);

        for (size_t i = 0; i<nouts.size(); ++i){
            //only the last one will have the tanh function
            layers.emplace_back(Layer(sz[i], sz[i+1], i!= nouts.size() -1));
        }
    };

    std::vector<Value> MLP :: operator()(const std::vector<Value>& x){
        std::vector<Value> current_act = x;
        for (auto & layer: layers){
            current_act = layer(current_act);
        }
        return current_act;
    }


    std::vector<Value> MLP::parameters()  {
        std::vector<Value> params;
        for (auto& layer: layers){
            auto l_params = layer.parameters();
            params.insert(params.end(), l_params.begin(), l_params.end());
        }
        return params;
    }