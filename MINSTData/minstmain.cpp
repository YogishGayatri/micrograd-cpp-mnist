#include "../Tensor/MLP.hpp"
#include "../Tensor/micrograd.hpp"
#include <sys/resource.h>
#include "../Tensor/optimizer.hpp"
#include "rawImages.hpp"
#include <algorithm>
#include<random>

int main(){
    std::vector<std::vector<double>> raw_images;
    std::vector<int> raw_labels;
    read_mnist_images("train-images-idx3-ubyte", raw_images);
    read_mnist_labels("train-labels-idx1-ubyte", raw_labels);

    std::vector<int> indices(raw_images.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::random_device rd;
    std::mt19937 g(rd());

    //MLP model(784, {128, 10});
    MLP model(784, {512, 256, 10});
    Adam optim(model.parameters(), 0.001);
    int BATCH_SIZE = 32;
    int EPOCHS = 5;

    for(int epoch = 0;epoch < EPOCHS; ++epoch){

        if (epoch == 3) {
        optim.lr *= 0.5;
        std::cout << "--- Learning Rate decayed to " << optim.lr << " ---\n";
        }
        if (epoch == 6) optim.lr *= 0.5;


        std::cout << "--- Epoch " << epoch << " ---\n";
        std::shuffle(indices.begin(), indices.end(), g);
        for (int i = 0 ; i < raw_images.size(); i += BATCH_SIZE){
            int current_batch_size = std::min(BATCH_SIZE, (int)raw_images.size() - i);
            std::vector<double> batch_x_flat;
            //std::vector<double> batch_y_flat;
            std::vector<int> batch_targets;
            for(int b = 0 ; b < current_batch_size;++b){
                
                int idx = indices[i+b];
                //batch_x_flat.insert(batch_x_flat.end(), raw_images[i+b].begin(), raw_images[i+b].end());
                
                for(double px : raw_images[idx]) {
                    batch_x_flat.push_back(px / 255.0); 
                }
                batch_targets.push_back(raw_labels[idx]);
                /*
                 std::vector<double> target(10, -1.0); 
                int label = raw_labels[idx];
                target[label] = 1.0;
                batch_y_flat.insert(batch_y_flat.end(), target.begin(), target.end());
                */
            }

            Tensor x({current_batch_size, 784}, batch_x_flat);
            //Tensor y({current_batch_size, 10}, batch_y_flat);
            optim.zero_grad();
            //Tensor yp = model.forward(x).tanh();

            Tensor logits = model.forward(x);
            Tensor loss = Tensor::cross_entropy_loss(logits, batch_targets);
            /*
            std::vector<double> minus_ones_data(10, -1.0);
            Tensor minus_ones({10}, minus_ones_data);
            Tensor diff = yp + (y * minus_ones);
            Tensor loss = diff * diff; // MSE Loss
            */
            loss.backward();
            optim.step();

            if (i % 1000 == 0) {
                double total_loss = 0;
                for(double v : loss.data()) total_loss += v;
                std::cout << "Img " << i << " Loss: " << total_loss / current_batch_size << "\n";
            }
        }

    }
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    double memory_mb = usage.ru_maxrss / (1024.0 * 1024.0); // Convert Bytes to MB
    
    std::cout << "\n========================================\n";
    std::cout << "  TENSOR PEAK MEMORY: " << memory_mb << " MB\n";
    std::cout << "========================================\n";


    std::cout << "\n--- Starting Evaluation ---\n";
    std::vector<std::vector<double>> test_images;
    std::vector<int> test_labels;
    read_mnist_images("t10k-images-idx3-ubyte", test_images);
    read_mnist_labels("t10k-labels-idx1-ubyte", test_labels);

    int correct = 0;
    int total = test_images.size();

    for (int i = 0; i < total; ++i) {
        std::vector<double> normalized_img = test_images[i];
        for(auto& val : normalized_img) val /= 255.0;
        Tensor x({1, 784}, normalized_img);
        Tensor yp = model.forward(x).tanh();
        int predicted = 0;
        double max_val = yp.data()[0];
        for (int k = 1; k < 10; ++k) {
            if (yp.data()[k] > max_val) {
                max_val = yp.data()[k];
                predicted = k;
            }
        }
        if (predicted == test_labels[i]) {
            correct++;
        }
        if (i < 10) {
             std::cout << "Img " << i << " | Pred: " << predicted << " | Actual: " << test_labels[i] << "\n";
        }
    }
    std::cout << "================================\n";
    std::cout << "FINAL ACCURACY: " << (double)correct / total * 100.0 << "%\n";
    std::cout << "================================\n";
    return 0;

}