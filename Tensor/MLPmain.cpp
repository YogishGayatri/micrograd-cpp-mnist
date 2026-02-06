#include "MLP.hpp"
#include <sys/resource.h>
#include "optimizer.hpp"
int main(){
    Tensor x({4, 3}, {
        2.0, 3.0, -1.0,  
        3.0, -1.0, 0.5,  
        0.5, 1.0, 1.0,   
        1.0, 1.0, -1.0   
    });

    
    Tensor y({4, 1}, {
         1.0, 
        -1.0, 
        -1.0, 
         1.0
    });
    MLP model(3, {4, 4, 1});
    AdaGrad optim(model.parameters(), 0.1);
    //Adam optim(model.parameters(), 0.05);
    for (int k = 0; k < 20; ++k){
        Tensor yp = model.forward(x);
        Tensor diff = yp + (y*Tensor({1}, {-1.0}));
        Tensor loss = diff* diff;
        //double total_loss_val = 0;
        //for(double v : loss.data()) total_loss_val += v;
        //model.xero_grad();
        optim.zero_grad();
        loss.backward();
        optim.step();
        double total_loss = 0;
        for(double v : loss.data()) total_loss += v;
        std::cout << "Step " << k << " Loss: " << total_loss << "\n";
        /*
        for(auto& p : model.parameters()){
            double lr = 0.05;
            for(size_t i =0; i<p.data().size();++i){
                p.data()[i] -= lr * p.grad()[i];
            }
        }
        std::cout << "Step " << k << " Loss: " << total_loss_val << "\n";
        */

    }

    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    double memory_mb = usage.ru_maxrss / (1024.0 * 1024.0); // Convert Bytes to MB
    
    std::cout << "\n========================================\n";
    std::cout << "  TENSOR PEAK MEMORY: " << memory_mb << " MB\n";
    std::cout << "========================================\n";

    return 0;



}