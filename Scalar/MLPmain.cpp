#include "MLP.hpp"
#include "micrograd.hpp"
#include <vector>
#include <sys/resource.h>

int main(){
    MLP model(3,{4,4,1});

    std::vector<std::vector<Value>> xs = {
        {Value(2.0), Value(3.0), Value(-1.0)},
        {Value(3.0), Value(-1.0), Value(0.5)},
        {Value(0.5), Value(1.0), Value(1.0)},
        {Value(1.0), Value(1.0), Value(-1.0)}
    };
    std::vector<Value> ys = {Value(1.0), Value(-1.0), Value(-1.0), Value(1.0)};
    double learning_rate = 0.05;
    for (int k = 0 ; k < 20; ++k){
        Value total_loss(0.0);
        for(size_t i = 0; i < xs.size(); ++i){
            std::vector<Value> scores = model(xs[i]);
            Value prediction = scores[0];

            Value diff = prediction - ys[i];
            Value loss = diff.pow(2);
            total_loss = total_loss + loss;
        }


        model.zero_grad();
        total_loss.backward();
        for (Value& p : model.parameters()){
            p.update(learning_rate * p.grad());

        }
        std::cout << "Step " << k << " | Loss: " << total_loss.data() << std::endl;
    }
    std::cout << "Training complete" <<std::endl;
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    double memory_mb = usage.ru_maxrss / (1024.0 * 1024.0); // Convert Bytes to MB
    
    std::cout << "\n========================================\n";
    std::cout << "  SCALAR PEAK MEMORY: " << memory_mb << " MB\n";
    std::cout << "========================================\n";


    return 0;

}