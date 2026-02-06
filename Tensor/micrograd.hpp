#ifndef MICROGRAD_HPP
#define MICROGRAD_HPP
#include <iostream>
#include <vector>
#include <set>
#include <memory>
#include <functional>
#include <numeric>
#include <cassert>

struct TensorImpl;

class Tensor {
    public:
    Tensor(std::vector<int> shape, const std::vector<double> & input_data);
    const std::vector<int>& shape() const;
    std::vector<double>& data() const;
    std::vector<double>& grad() const;

    Tensor operator+(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor matmul(const Tensor& other) const;
    static Tensor cross_entropy_loss(Tensor logits, const std::vector<int>& targets);
    void backward();
    Tensor tanh() const;
    void print() const;
    void update(double step);

    friend std::ostream& operator<<(std::ostream& os, const Tensor& v);
    private:
    std::shared_ptr<TensorImpl> ptr;


};
#endif