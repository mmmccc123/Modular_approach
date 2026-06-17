import numpy as np



def make_topolical_map(object_map):


    topological_graph = {"object": {},"relations":[]}

    index = list(object_map)

    # get object infomation
    for target_id , obj in object_map.items():
        topological_graph["object"][target_id] = {
            "class":    obj["class"],
            "pos":      obj["world_pos"],
            "depth_m":  obj["depth_m"]
        }

    # iterate in all the object number
    for i in range(len(index)):
        for j in range(i+1 , len(index)):
            a = object_map[index[i]]
            b = object_map[index[j]]
            # want to get b's location based on a
            pa = np.array(a["world_pos"])
            pb = np.array(b["world_pos"])


            # get relative position
            dist = np.linalg.norm(pa  - pb)
            dx = pb[0] - pa[0]
            dz = pb[2] - pa[2]

            if dist < 1 :
                relation = "next to"
            elif abs(dx) > abs(dz) :
                if dx > 0:
                    relation = "left of"
                else:
                    relation = "right of" 
            else: 
                if dz > 0:
                    relation = "behind"
                else:
                    relation = "in front of"

            topological_graph["relations"].append({
                "subject"       : index[i],
                "subject_class" : a["class"],
                "relation"      : relation,
                "object"        : index[j],
                "object_class"  : b["class"],
                "distance_m"    : round(dist , 2),
            })

    return topological_graph