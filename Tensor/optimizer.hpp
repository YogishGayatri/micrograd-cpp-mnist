#ifndef OPTIMIZER_HPP
#define OPTIMIZER_HPP
#include "micrograd.hpp"
#include <vector>

class Optimizer {
    public:
    std::vector<Tensor> params;
    double lr;
    Optimizer(std::vector<Tensor> parameters, double learning_rate) : params(parameters), lr(learning_rate) {}
    virtual void step() = 0;

    void zero_grad(){
        for (auto& p : params){
            std::fill(p.grad().begin(), p.grad().end(), 0.0);
        }
    }

};
class AdaGrad : public Optimizer {
    public :
    std::vector<std::vector<double>> cache;
    double epsilon = 1e-8 ;
    AdaGrad(std::vector<Tensor> parameters, double learning_rate) : Optimizer(parameters, learning_rate){
        for (auto& p : params){
            cache.push_back(std::vector<double>(p.data().size(), 0.0));
        }
    }

    void step() override {
        for(size_t i = 0 ; i< params.size(); ++i){
            Tensor& p  = params[i];
            std::vector<double>& h = cache[i];

            for (size_t j = 0; j< p.data().size(); ++j){
                h[j] += p.grad()[j] * p.grad()[j];
                p.data()[j] -= lr * p.grad()[j] / (std::sqrt(h[j]) + epsilon);
            }
        }
    }
}; 

 class RMSProp : public Optimizer{
    public :
    std::vector<std::vector<double>> cache;
    double decay_rate = 0.99;
    double epsilon = 1e-8 ;
    RMSProp(std::vector<Tensor> parameters, double learning_rate, double decay=0.99) : Optimizer(parameters, learning_rate), decay_rate(decay){
        for (auto& p : params){
            cache.push_back(std::vector<double>(p.data().size(), 0.0));
        }
    }

    void step() override {
        for(size_t i = 0 ; i< params.size(); ++i){
            Tensor& p  = params[i];
            std::vector<double>& h = cache[i];

            for (size_t j = 0; j< p.data().size(); ++j){
                double g = p.grad()[j];
                h[j] = decay_rate * h[j] + (1-decay_rate) * g * g;
                p.data()[j] -= lr * g/(std::sqrt(h[j]) + epsilon);
            }
        }
    }
};


class Adam: public Optimizer {
    public:
        std::vector<std::vector<double>> m; //this is the momentum
        std::vector<std::vector<double>> v; //this is the vector product of grad
        double beta1 = 0.9;
        double beta2 = 0.999;
        double epsilon = 1e-8;
        int t = 0;

        Adam(std::vector<Tensor> parameters , double learning_rate=0.001)
            : Optimizer(parameters, learning_rate) {
                for(auto& p :params){
                    size_t size = p.data().size();
                    m.push_back(std::vector<double>(size, 0.0));
                    v.push_back(std::vector<double>(size, 0.0));
                }
            }

            void step() override {
                t++ ; //timestep increased for the bias correction this is done because initially the momentum is not that significant
                for(size_t i = 0; i < params.size(); ++i){
                    Tensor& p = params[i];
                    std::vector<double>& m_i = m[i];
                    std::vector<double>& v_i = v[i];
                    for(size_t j = 0; j< p.data().size(); ++j){
                        double g = p.grad()[j];
                        m_i[j] = beta1 * m_i[j] + (1.0 - beta1) * g;
                        v_i[j] = beta2 * v_i[j] + (1.0 - beta2) * g * g;
                        //bias correction
                        double m_hat = m_i[j] / (1.0 - std::pow(beta1, t)); //in the intial steps your m_i[j] will lean towards zero so you divide be lower numbers and make the m to be more
                        double v_hat = v_i[j] / (1.0 - std::pow(beta2, t)); 
                        p.data()[j] -= lr * m_hat / (std::sqrt(v_hat) + epsilon);
                    }

                }
            }


};

#endif