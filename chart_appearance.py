"""Consistent, readable chart palettes for both native app appearances."""
import streamlit as st

# Mid-light colors remain distinguishable on both page backgrounds.
COLORS = ['#3995cd', '#cd8738', '#42a67e', '#a282d5', '#d56e91', '#718b9c']


def plotly_chart(figure, **kwargs):
    """Style app charts without changing underlying values or scalar limits."""
    for index, trace in enumerate(figure.data):
        color = COLORS[index % len(COLORS)]
        if trace.type in ('scatter', 'bar', 'box', 'histogram'):
            trace.marker.color = color
            if trace.type == 'scatter':
                trace.line.color = color
                trace.line.width = 2.5
        elif trace.type == 'heatmap':
            trace.colorscale = 'Cividis'
    figure.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    return st.plotly_chart(figure, **kwargs)
