"""Unit testing file for Linked Lists lab file"""

import pytest
from dijkstra import Edge, Graph


# Problem 1
def test_graph():
    """Test code for the graph class creation methods"""
    g = Graph(directed=True) #initialize graph
    #test the add_node function
    g.add_node("A")
    g.add_node("B")
    assert "A" in g.d
    assert "B" in g.d
    assert g.d["A"] == set()
    assert g.d["B"] == set()
    #test the add_edge function
    g.add_edge("A", "B", 5)
    assert Edge("B", 5) in g.d["A"]
    assert Edge("A", 5) not in g.d["B"]
    #test the remove_edge function
    g.remove_edge("A","B")
    assert Edge("B", 10) not in g.d["A"]
    with pytest.raises(KeyError):
        g.remove_edge("A","B")
    #test the remove_node function
    g.add_edge("A","B",7)
    g.add_edge("B","C",3)
    g.remove_node("B")
    assert "B" not in g.d
    assert Edge("B",7) not in g.d["A"]
    assert Edge("B",3) not in g.d["C"]
    with pytest.raises(KeyError):
        g.remove_node("D")
    #Initialize un undirected graph
    g2 = Graph(directed=False)
    g2.add_edge("X","Y",4)
    assert Edge("Y",4) in g2.d["X"]
    assert Edge("X",4) in g2.d["Y"]
    #Test remove function for an undirected graph
    g2.remove_edge("X","Y")
    assert Edge("Y",4) not in g2.d["X"]
    assert Edge("X",4) not in g2.d["Y"]

def test_shortest_path():
    """Test code for the shortest_path() method of the Graph class"""
    # Undirected graph
    graph = Graph({'A': {Edge('B', 1), Edge('D', 100)},
                   'B': {Edge('A', 1), Edge('C', 1), Edge('D', 100)},
                   'C': {Edge('B', 1), Edge('D', 1)},
                   'D': {Edge('A', 100), Edge('B', 100), Edge('C', 1)}})

    v1, t1 = graph.shortest_path('A', 'D')
    assert v1 == 3, "Incorrect weight sum"
    assert t1 == ['A', 'B', 'C', 'D'], "Incorrect path"

    graph.remove_edge('A', 'B')
    v2, t2 = graph.shortest_path('A', 'D')
    assert v2 == 100, "Incorrect weight sum"
    assert t2 == ['A', 'D'], "Incorrect path"

    with pytest.raises(KeyError):
        graph.shortest_path('A', 'Not a node')

    # Directed graph
    graph = Graph({'A': {Edge('D', 100)},
                   'B': {Edge('A', 1), Edge('D', 100)},
                   'C': {Edge('B', 1), Edge('D', 1)},
                   'D': {Edge('A', 100), Edge('B', 100), Edge('C', 1)}},
                  directed=True)

    v1, t1 = graph.shortest_path('A', 'D')
    assert v1 == 100, "Incorrect weight sum"
    assert t1 == ['A', 'D'], "Incorrect path"

    graph.add_edge('A', 'D', weight=1)
    v2, t2 = graph.shortest_path('A', 'B')
    assert v2 == 3, "Incorrect weight sum"
    assert t2 == ['A', 'D', 'C', 'B'], "Incorrect path"
