#include "micrograd.hpp"
#include <algorithm>
#include <cmath>

struct TensorImpl {
    std::vector<double> data;
    std::vector<double> grad;
    std::vector<int> shape;

    std::vector<Tensor> _prev;
    std::function<void()> _backward;

    TensorImpl(std::vector<int> s, std::vector<double> d) : shape(s), data(d), _prev({}){
        grad.resize(data.size(), 0.0);
        _backward = [](){};
    }
};

int get_size(const std::vector<int>& shape){
    if(shape.empty()) return 0;
    return std::accumulate(shape.begin(), shape.end(),1,std::multiplies<int>());
}

Tensor :: Tensor(std::vector<int> shape, const std::vector<double> & input_data)
{
    int size = get_size(shape);
    std::vector<double> d  = input_data;
    if(d.empty())
    {
        d.resize(size,0.0);
    }else{
        if(d.size() != size){
            throw std::runtime_error("Data size does not match the shape");
        }
    }
    ptr = std::make_shared<TensorImpl>(shape, d);
    
}

const std::vector<int>& Tensor::shape() const { return ptr->shape;}

std::vector<double>& Tensor::data() const { return ptr->data;}

std::vector<double>& Tensor::grad() const { return ptr->grad;}


Tensor Tensor::operator+(const Tensor& other) const {

    int M = this->shape()[0];
    int N = this->shape()[1];
    //sameshape matrix addition 
    //broadcasting used for matrix addition with constant

    bool same_shape = (this->shape() == other.shape());
    bool broadcasting = (other.shape().size() == 1 && other.shape()[0] == N);

    if (!same_shape && !broadcasting) {
        throw std::runtime_error("Shape mismatch: Cannot add these Tensors.");
    }
    std::vector<double> out_data(M * N);
    for (int i = 0 ; i<M;++i){
        for (int j = 0; j < N; ++j){
            if (same_shape) {
            out_data[i * N + j] = ptr->data[i * N + j] + other.ptr->data[i * N + j];
        } else {
            //broadcasting
            out_data[i * N + j] = ptr->data[i * N + j] + other.ptr->data[j];
        }
        }
    }

    Tensor out({M,N}, out_data);
    out.ptr->_prev = {*this, other};

    TensorImpl* out_ptr = out.ptr.get();
    TensorImpl* lhs_ptr = ptr.get();
    TensorImpl* rhs_ptr = other.ptr.get();

    out.ptr->_backward = [out_ptr, lhs_ptr, rhs_ptr, same_shape]() mutable {
        int M = lhs_ptr->shape[0];
        int N = lhs_ptr->shape[1];

        for(int i =0;i<M;++i){
            for (int j = 0 ; j< N ; ++ j){
                int idx = i * N + j;
                double g = out_ptr->grad[idx];
                lhs_ptr->grad[idx] += g;
                if(same_shape){
                    rhs_ptr->grad[idx] += g;
                } else {
                    rhs_ptr->grad[j] += g;
                }
            }

        }
    };
    return out;
}

Tensor Tensor::matmul(const Tensor& other) const {
    int M = this->shape()[0];
    int K = this->shape()[1];
    int N = other.shape()[1]; //this M *  K other  K * N
    std::vector<double> out_data(M*N, 0.0);
    for (int m=0; m<M; ++m){
        for (int n = 0; n<N; ++n){
            double sum = 0.0;
            for (int k = 0 ; k < K; ++k){
                sum += ptr->data[m*K + k] * other.ptr->data[k*N+n];
            }
            out_data[m * N + n] = sum;
        }
    }
    Tensor out({M,N}, out_data);
    out.ptr->_prev = {*this, other};

    TensorImpl* out_ptr = out.ptr.get();
    TensorImpl* lhs_ptr = ptr.get();
    TensorImpl* rhs_ptr = other.ptr.get();
    // NOW THE CYCLE IS FORMED:
    // 1. 'out' variable owns 'ptr' (TensorImpl)
    // 2. 'ptr' (TensorImpl) owns '_backward' (Lambda)
    // 3. '_backward' (Lambda) owns a copy of 'out'
    // 4. That copy of 'out' owns 'ptr' (TensorImpl)

    //previous code

    // out.ptr->_backward = [out, lhs = *this, rhs = other]() lambda held another out and hence it would never vanish

    out.ptr->_backward = [out_ptr, lhs_ptr, rhs_ptr]() mutable {
        int M = lhs_ptr->shape[0];
        int K = lhs_ptr->shape[1];
        int N = rhs_ptr->shape[1];

        for(int m=0; m< M ; ++m){
            for(int k=0; k<K;++k){
                double acc = 0.0;
                for (int n=0;n<N;++n){
                    acc += out_ptr->grad[m*N + n] * rhs_ptr->data[k*N + n];
                }
                lhs_ptr->grad[m*K + k] += acc;
            }
        }
        for(int k=0;k<K;++k){
            for(int n=0;n<N;++n){
                double acc = 0.0;
                for(int m=0;m<M;++m){
                    acc += lhs_ptr->data[m*K + k] * out_ptr->grad[m*N +n];
                }
                rhs_ptr->grad[k*N+n] += acc;
            }
        }

    };
    return out;
}
Tensor Tensor::tanh() const{
    std::vector<double> out_data = ptr->data;
    for(auto& val:out_data) val = std::tanh(val);
    Tensor out(shape(),out_data);
    out.ptr->_prev = {*this};


    TensorImpl* out_ptr = out.ptr.get();
    TensorImpl* src_ptr = ptr.get();

    out.ptr->_backward = [out_ptr, src_ptr]() mutable{
        for(size_t i=0;i<out_ptr->data.size();++i){
            double t = out_ptr->data[i];
            double dt = (1 - t * t);
            src_ptr->grad[i] += dt * out_ptr->grad[i];
        }
    };
    return out;
}

void Tensor::backward(){
    std::vector<TensorImpl*> topo;
    std::set<TensorImpl*> visited;
    std::function<void(TensorImpl*)> build_topo = [&] (TensorImpl* v){
        if(visited.find(v) == visited.end()){
            visited.insert(v);
            for(auto & child : v->_prev) build_topo(child.ptr.get());
            topo.push_back(v);
        }
    };
    build_topo(this->ptr.get());

    //set the first node to be one 
    std::fill(ptr->grad.begin(), ptr->grad.end(),1.0);
    for (auto it = topo.rbegin();it!=topo.rend();++it){
        (*it)->_backward();
    }
}

void Tensor :: print() const {
        std::cout << "Tensor " << shape()[0] << "x" << (shape().size()>1?shape()[1]:1) << ":\n";
        for(auto v : ptr->data) std::cout << v << " ";
        std::cout << "\nGrads:\n";
        for(auto g : ptr->grad) std::cout << g << " ";
        std::cout << "\n\n";
}

Tensor Tensor::operator*(const Tensor& other) const {
    int M = shape()[0];
    int N = shape()[1];

    bool same_shape = (this->shape() == other.shape());
    bool broadcasting = (other.shape().size() == 1 && other.shape()[0] == N);

    if (!same_shape && !broadcasting) {
        throw std::runtime_error("Shape mismatch: Cannot multiply these Tensors.");
    }

    std::vector<double> out_data(M * N);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            if (same_shape){
                out_data[i * N + j] = ptr->data[i * N + j] * other.ptr->data[i * N + j];
            }else{
                out_data[i * N + j] = ptr->data[i * N + j] * other.ptr->data[j];
            }
            
        }
    }
    Tensor out({M, N}, out_data);
    out.ptr->_prev = {*this, other};


    TensorImpl* out_ptr = out.ptr.get();
    TensorImpl* lhs_ptr = ptr.get();
    TensorImpl* rhs_ptr = other.ptr.get();


    out.ptr->_backward = [out_ptr, lhs_ptr, rhs_ptr, same_shape]() mutable {
        int M = lhs_ptr->shape[0];
        int N = lhs_ptr->shape[1];

        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                double g = out_ptr->grad[i * N + j];
                double rhs_val;
                if (same_shape) {
                    rhs_val = rhs_ptr->data[i * N + j]; 
                } else {
                    rhs_val = rhs_ptr->data[j];         
                }

                lhs_ptr->grad[i * N + j] += g * rhs_val;
                if(same_shape){
                    rhs_ptr->grad[i * N + j] += g * lhs_ptr->data[i * N + j];
                }else{
                    rhs_ptr->grad[j] += g * lhs_ptr->data[i * N + j];
                }
                
            }
        }
    };
    return out;
}

Tensor Tensor::cross_entropy_loss(Tensor logits, const std::vector<int>& targets){
    int B = logits.shape()[0];
    int C = logits.shape()[1];
    double total_loss = 0.0;
    std::vector<double> probs(B*C);
    for(int b=0;b<B;++b){
        double max_val = -1e9;
        for(int c = 0; c<C;++c){
            double val = logits.data()[b*C+c];
            if (val > max_val) max_val =val;
        }
        double sum_Exp = 0.0;
        for (int c = 0; c<C;++c){
            double e = std::exp(logits.data()[b*C+c] - max_val);
            probs[b*C + c] = e;
            sum_Exp +=e;
        }
        for(int c = 0; c<C; ++c){
            probs[b*C + c] /= sum_Exp;
        }
        int correct_class = targets[b];
        total_loss += -std::log(probs[b*C + correct_class] + 1e-8);
    }
    double final_loss_val = total_loss / B;
    Tensor out({1}, {final_loss_val});
    out.ptr->_prev = {logits};
    TensorImpl* out_ptr = out.ptr.get();
    TensorImpl* logits_ptr = logits.ptr.get();
    out.ptr->_backward = [out_ptr, logits_ptr, probs, targets, B , C](){
        double d_loss = out_ptr->grad[0];
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < C; ++c) {
                double p = probs[b * C + c];
                double indicator = (c == targets[b]) ? 1.0 : 0.0;
                double grad = (p - indicator) / B; 
                logits_ptr->grad[b * C + c] += grad * d_loss;
            }
        }
    };

    return out;

}