#include<random>
#include "MLP.hpp"

Tensor random_tensor(std::vector<int> shape){
    int size = 1;
    for (int s : shape) size *=s ;
    double limit = 1.0;
    if(shape.size() == 2) {
        limit = std::sqrt(6.0 / (shape[0] + shape[1]));
    }
    std::vector<double> data(size);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dis(-1.0, 1.0);
    for(int i=0; i<size; ++i) data[i] = dis(gen);
    return Tensor(shape, data);
}

Layer::Layer(int nin, int nout, bool nonlin) : w(random_tensor({nin,nout})),
                        b(Tensor({nout}, std::vector<double>(nout,0.0))),
                        nonlin(nonlin){}
Tensor Layer::forward(Tensor x){
    Tensor out = x.matmul(w);
    out = out + b;

    if (nonlin){
        return out.tanh();
    }
    return out;
}

std::vector<Tensor> Layer::parameters(){
    return {w,b};
}

MLP::MLP(int input_dim, std::vector<int> layer_sizes) {
    std::vector<int> sz = {input_dim};
    sz.insert(sz.end(), layer_sizes.begin(),layer_sizes.end());
    for (size_t i = 0; i< layer_sizes.size(); ++i){
        layers.emplace_back(Layer(sz[i], sz[i+1], i != layer_sizes.size()-1));
    }
}
Tensor MLP::forward(Tensor x){
    for (auto& layer : layers){
        x = layer.forward(x);
    }
    return x;
};

std::vector<Tensor> MLP::parameters(){

    std::vector<Tensor> params;
    for(auto& layer : layers){
        auto p = layer.parameters();
        params.insert(params.end(), p.begin(),p.end());
    }
    return params;
};
