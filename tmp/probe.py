import sys
p = open("tmp/probe.txt", "w")
p.write("python=" + sys.version.split()[0])
p.close()
print("probe written")
