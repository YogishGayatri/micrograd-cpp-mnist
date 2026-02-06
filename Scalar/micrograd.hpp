#ifndef MICROGRAD_H
#define MICROGRAD_H
#include <iostream>
#include <vector>
#include <memory>
#include <string>
#include <functional>

struct ValueImpl;

class Value {
public:

    Value(double data, std::vector<Value> children = {}, std::string op = "");


    double data() const;
    double grad() const;
    void set_grad(double g);


    void backward();


    Value operator+(const Value& other) const;
    Value operator*(const Value& other) const;
    Value operator-(const Value& other) const;
    Value operator/(const Value& other) const;
    Value pow(double exponent) const;
    Value tanh() const;
    void update(double step);


    friend std::ostream& operator<<(std::ostream& os, const Value& v);

private:
    std::shared_ptr<ValueImpl> ptr;
};


#endif