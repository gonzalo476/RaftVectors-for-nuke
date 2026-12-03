# Adds RaftVectors to the Nodes toolbar. This folder must be in NUKE_PATH
# (or added with nuke.pluginAddPath in your ~/.nuke/init.py).
import nuke

nuke.menu("Nodes").addCommand("Filter/RaftVectors", "nuke.createNode('RaftVectors')")
