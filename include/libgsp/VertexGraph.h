//
// Created by mohammad on 8/12/25.
//

#ifndef LIBGSP_VERTEXGRAPH_H
#define LIBGSP_VERTEXGRAPH_H

#include "libgsp/utils/Export.h"
#include <utility>
#include <vector>
#include <optional>
#include <iterator>

#include <Eigen/Eigen>

#include "libgsp/utils/Logging.h"


// Forward declarations for iterators
namespace gsp {
//    class VertexIterator;
//    class ConstVertexIterator;
    namespace detail {
        template<bool is_const> class TemplateVertexIteratorIsConst;
        template<class It> class ReverseVertexIterator;
    }
    using VertexIterator = detail::TemplateVertexIteratorIsConst<false>;
    using ConstVertexIterator = detail::TemplateVertexIteratorIsConst<true>;
    class VertexGraph;
    class Coord;
    struct Node;
}  // namespace gsp

class GSP_API gsp::Coord {
public:
    Coord() noexcept : x_(0), y_(0), z_(0), graph_(nullptr), idx_(0u) {}
    Coord(double x, double y, double z = 0) noexcept : Coord(x, y, z, nullptr, 0u) {}
    Coord(const gsp::Coord& other);

    gsp::Coord& operator=(const gsp::Coord& other);
    gsp::Coord& operator=(gsp::Coord&& other);
    [[nodiscard]] double x() const noexcept {return x_;}
    [[nodiscard]] double y() const noexcept {return y_;}
    [[nodiscard]] double z() const noexcept {return z_;}
    void set(double x, double y, double z = 0.);
    void set(const gsp::Coord& other, bool ownership=false);
    void setX(double x);
    void setY(double y);
    void setZ(double z);

    gsp::Coord detach() const;
    bool isDetached() const;

protected:
    Coord(double x, double y, double z, VertexGraph* graph, uint32_t idx) noexcept :
            x_(x), y_(y), z_(z), graph_(graph), idx_(idx) {}
    double x_, y_, z_;
    uint32_t idx_ = 0u;
    VertexGraph* graph_ = nullptr;
    friend class gsp::VertexGraph;
};

struct gsp::Node {
    Node() = default;
    Node(uint32_t id, const Coord& coord, const std::string& name):
            id(id), coord(coord), name(name) {}
    uint32_t id;
    gsp::Coord coord;
    std::string name;
};



class GSP_API gsp::VertexGraph {
public:
    using CoordMat = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
    static uint32_t numGraphs() { return num_graphs_; }

    explicit VertexGraph(uint32_t);
    VertexGraph(const gsp::VertexGraph& other) = delete;
    VertexGraph(gsp::VertexGraph&& other) noexcept;
    explicit VertexGraph(const gsp::VertexGraph* other) noexcept;
    virtual ~VertexGraph();

    gsp::VertexGraph& operator=(const gsp::VertexGraph& other) = delete;
    gsp::VertexGraph& operator=(gsp::VertexGraph&& other) noexcept;

    [[nodiscard]] uint32_t id() const noexcept { return id_; }

    virtual void setCoords(const Eigen::MatrixXd& coords);
    virtual void setCoords(const std::vector<gsp::Coord>& coords);
    virtual void setCoord(uint32_t idx, const gsp::Coord& coord);
    virtual void setCoord(uint32_t row, uint32_t col, double value);
    virtual void setCoord(uint32_t idx, double x, double y, double z);
    virtual void setNames(const std::vector<std::string>&);
    virtual gsp::Coord coord(uint32_t idx);
    virtual const gsp::Coord coord(uint32_t idx) const;
    virtual std::string name(uint32_t idx) const;

    virtual std::vector<gsp::Node> nodes() const;

    // Iterator methods
    VertexIterator begin();
    VertexIterator end();
    ConstVertexIterator begin() const;
    ConstVertexIterator end() const;
    ConstVertexIterator cbegin() const;
    ConstVertexIterator cend() const;

    // Reverse iterator methods
    detail::ReverseVertexIterator<VertexIterator> rbegin();
    detail::ReverseVertexIterator<VertexIterator> rend();
    detail::ReverseVertexIterator<ConstVertexIterator> rbegin() const;
    detail::ReverseVertexIterator<ConstVertexIterator> rend() const;
    detail::ReverseVertexIterator<ConstVertexIterator> crbegin() const;
    detail::ReverseVertexIterator<ConstVertexIterator> crend() const;

    // Getters
    uint32_t numNodes() const { return num_nodes_; }
    const std::vector<std::string>& names() const { return names_; }
    const CoordMat& coords() const { return coords_; }
    std::string type() const { return type_; }

    // Setters
    void setCoords(const CoordMat& coords);

    // Clear methods
    void clearNames();
    void clearCoords();


    // operators
    gsp::VertexGraph& iadd(const gsp::VertexGraph& other);
    gsp::VertexGraph& operator+=(const gsp::VertexGraph& other);
    gsp::VertexGraph add(const gsp::VertexGraph& other) const;
    gsp::VertexGraph operator+(const gsp::VertexGraph& other) const;
    gsp::VertexGraph mul(const gsp::VertexGraph& other) const;
    gsp::VertexGraph operator*(const gsp::VertexGraph& other) const;

    std::string default_name_format = "v%u";   // printf style, one argument: the index





protected:
    std::string type_;

private:
    static uint32_t num_graphs_;

    uint32_t num_nodes_;
    uint32_t id_;
    std::vector<std::string> names_; // Names of vertices
    CoordMat coords_; // size fixed elsewhere to (num_nodes x 3)
};

#include "libgsp/iterators/VertexIterator.h"


#endif  // LIBGSP_VERTEXGRAPH_H
