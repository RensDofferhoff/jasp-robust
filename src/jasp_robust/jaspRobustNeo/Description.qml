import QtQuick
import JASP.Module

Description
{
	name:			"jaspRobustNeo"
	title:			qsTr("Robust Statistics (NEO)")
	icon:			"analysis-robust.svg"
	description:	qsTr("Robust versions of classical statistical analyses")
	version:		"0.1.0"
	author:			"JASP Team"
	maintainer:		"JASP Team <info@jasp-stats.org>"
	website:		"jasp-stats.org"
	license:		"GPL (>= 2)"
	hasWrappers:	false
	preloadData:	true

	GroupTitle
	{
		title:  qsTr("Robust Classical Analyses")
		icon:	"analysis-robust.svg"
	}

	Analysis { title: qsTr("Robust ANOVA");					qml: "AnovaRobust.qml";					func: "AnovaRobust"					}
	Analysis { title: qsTr("Robust Repeated Measures ANOVA");	qml: "AnovaRepeatedMeasuresRobust.qml";	func: "AnovaRepeatedMeasuresRobust"	}
	Analysis { title: qsTr("Robust ANCOVA");					qml: "AncovaRobust.qml";				func: "AncovaRobust"				}
	Analysis { title: qsTr("Robust Linear Regression");		qml: "RegressionLinearRobust.qml";		func: "RegressionLinearRobust"		}
	Analysis { title: qsTr("Robust Correlation");			qml: "CorrelationRobust.qml";			func: "CorrelationRobust"			}
}
