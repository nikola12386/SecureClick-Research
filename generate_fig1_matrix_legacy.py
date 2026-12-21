"""Recreate Fig. 1 with a centered Test on header; presentation only.
Counts, ordering, box names, palette, and original 2052 × 948 canvas are fixed.
Exports 600-DPI PNG and a vector PDF. No data files or models are accessed.
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

W, H, DPI = 2052, 948, 600
FILL, EDGE, ACCENT = '#eef4f8', '#1c2732', '#204b69'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=Path('.'))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W/DPI, H/DPI), dpi=DPI, facecolor='white')
    ax = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0)); ax.axis('off')
    matplotlib.rcParams['font.family'] = 'DejaVu Sans'
    texts = []
    def t(x,y,s,size,bold=False,color='black',ha='center'):
        item = ax.text(x,y,s,ha=ha,va='center',fontsize=size,fontweight='bold' if bold else 'normal',color=color)
        texts.append(item)
        return item
    # The added header uses exactly the same type and baseline as Fit on.
    t(32,49,'Fit on',6.8,True,ha='left')
    t((762+1595)/2,49,'Test on',6.8,True)
    t(762,143,'PhreshPhish',7.0,True)
    t(1595,143,'DeepURLBench',7.0,True)
    t(762,230,'4,000 test',6.2)
    t(1595,230,'8,745 test',6.2)
    for y,name,count in [(402,'Phresh','2,863 + 717'),(745,'Deep','10,865 + 5,444')]:
        t(32,y,name,6.8,True,ha='left')
        t(32,y+91,count,5.8,ha='left')
    for x,y,letter,description,shaded in [
        (437,315,'P','Within source',True),(1229,315,'A','Source transfer',False),
        (437,656,'C','Reverse transfer',False),(1229,656,'B','Chronological',True)]:
        ax.add_patch(Rectangle((x,y),752,269,facecolor=FILL if shaded else 'white',edgecolor=EDGE,linewidth=.70))
        t(x+376,y+87,letter,9.0,True,ACCENT)
        t(x+376,y+194,description,6.5)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    boxes=[v.get_window_extent(renderer) for v in texts]
    for i,b in enumerate(boxes):
        assert b.x0>=0 and b.y0>=0 and b.x1<=W and b.y1<=H, f'Clipping: {texts[i].get_text()}'
        for j,a in enumerate(boxes[:i]):
            assert not b.overlaps(a), f'Text overlap: {texts[i].get_text()} and {texts[j].get_text()}'
    fig.savefig(args.output_dir/'Fig1_Training_Validation_Test_Matrix.png',dpi=DPI,facecolor='white',pad_inches=0)
    fig.savefig(args.output_dir/'Fig1_Training_Validation_Test_Matrix.pdf',facecolor='white',pad_inches=0)
    print('PASS: text bounds and overlaps; 600-DPI PNG + vector PDF')
    plt.close(fig)

if __name__=='__main__':
    main()
