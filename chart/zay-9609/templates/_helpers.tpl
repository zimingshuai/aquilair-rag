{{- define "service.image" -}}
{{- printf "%s:%s" .Values.image.repository (default (.Chart.Version) .Values.image.tag) -}}
{{- end -}}

{{- define "app.deployment.apiVersion" -}}
{{- if semverCompare "<1.9-0" .Capabilities.KubeVersion.GitVersion -}}
{{- print "apps/v1beta2" -}}
{{- else -}}
{{- print "apps/v1" -}}
{{- end -}}
{{- end -}}

{{- define "standard.label" -}}
choerodon.io/release: {{ .Release.Name | quote }}
component: algo-python-runtime
{{- end -}}

{{- define "server.port" -}}
{{- if .Values.service -}}
{{ default (9601) .Values.service.port }}
{{- else -}}
9601
{{- end -}}
{{- end -}}

{{- define "match.label" -}}
choerodon.io/release: {{ .Release.Name | quote }}
{{- end -}}

{{- define "pod.labels" -}}
choerodon.io/version: {{ .Chart.Version | quote }}
choerodon.io/service: algo-python-runtime
choerodon.io/metrics-port: {{ include "server.port" . | quote }}
{{ include "standard.label" . }}
{{- end -}}

{{- define "logging.label" -}}
{{- if .Values.logs }}
choerodon.io/logs-parser: {{ .Values.logs.parser }}
{{- end -}}
{{- end -}}

{{- define "monitoring.annotations" -}}
{{- if and .Values.metrics .Values.metrics.enabled }}
choerodon.io/metrics-group: {{ .Values.metrics.group | quote }}
choerodon.io/metrics-path: {{ .Values.metrics.path | quote }}
{{- end -}}
{{- end -}}

{{- define "main.component" -}}
algo-python-runtime
{{- end -}}
