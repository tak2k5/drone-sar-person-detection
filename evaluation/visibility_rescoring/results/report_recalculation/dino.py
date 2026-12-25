import tinh53 as t
g=t.L('dd/ket_qua_DLp2tnd/test_DLp2tnd_nomad'); 
G,Y=t.he(['Lp2tnd'],'test','nomad'); ids={i['id'] for i in g['gt']['images']}&t.nid(G,(10,30,50)); print(len(ids))
print('DINO-V1',t.bang(G,g['dets'],ids,(20,40))); print('B-V1',t.bang(G,[d for d in Y if d['image_id'] in ids],ids,(20,40)))
